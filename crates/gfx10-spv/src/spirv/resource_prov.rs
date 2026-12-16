//! Opt-in read-only resource provenance, defensive self-write revocation, and
//! pure-ISA 1D vs. non-1D image write disjointness for Fragment helper-lane
//! faithfulness (`helper_lane.rs`).

use super::alu_spec::Ty;
use super::root::SgprBinding;
use super::{ReadOnlyResource, inline_bits, is_exec_reg, is_vcc_reg};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Inst, M0, Program, Reg, Value};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ProvAtom {
    RootDescDword {
        field: usize,
        dword: u32,
    },
    TablePtr32 {
        field: usize,
        range: u32,
    },
    TablePtrLo {
        group: u32,
        field: usize,
        range: u32,
        offset: u64,
    },
    TablePtrHi {
        group: u32,
    },
    TableDescDword {
        field: usize,
        range: u32,
        byte_offset: u64,
    },
    RootPtrLo {
        field: usize,
        lo_dword: u32,
    },
    RootPtrHi {
        field: usize,
        lo_dword: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProvState {
    Top,
    Known(ProvAtom),
    Bottom,
}

fn meet_prov(a: ProvState, b: ProvState) -> ProvState {
    match (a, b) {
        (ProvState::Top, x) | (x, ProvState::Top) => x,
        (ProvState::Known(x), ProvState::Known(y)) if x == y => ProvState::Known(x),
        _ => ProvState::Bottom,
    }
}

#[derive(Clone)]
enum ScalarDef {
    Phi { block: usize, args: Vec<Value> },
    Select { scc: Value, t: Value, f: Value },
}

pub(super) struct ResourceProvenance {
    pub(super) has_image_writes_1d: bool,
    pub(super) has_image_writes_non_1d: bool,
    pub(super) has_mem_writes: bool,
    sampled_images_disjoint: bool,
    image_loads_disjoint: bool,
    active_resources: Vec<ReadOnlyResource>,
    atoms: HashMap<Value, ProvAtom>,
    copies: HashMap<Value, Value>,
    defs: HashMap<Value, ScalarDef>,
}

fn is_ordinary_scalar(reg: Reg) -> bool {
    matches!(reg, Reg::S(c) if c != M0 && !is_exec_reg(reg) && !is_vcc_reg(reg))
}

fn const_scalar_op(
    inst: &Inst,
    op: &Operand,
    const_u32: &HashMap<Value, u32>,
    types: &HashMap<Value, Ty>,
) -> Option<u32> {
    if let Some(bits) = inline_bits(op) {
        return Some(bits);
    }
    match *op {
        Operand::Scalar { code, .. } if code == NULL => Some(0),
        Operand::Scalar { code, dwords: 1 } if is_ordinary_scalar(Reg::S(code)) => inst
            .read(Reg::S(code))
            .filter(|v| types.get(v).copied() != Some(Ty::Bool))
            .and_then(|v| const_u32.get(&v).copied()),
        _ => None,
    }
}

fn intervals_overlap(a_start: u64, a_len: u64, b_start: u64, b_len: u64) -> bool {
    let Some(a_end) = a_start.checked_add(a_len) else {
        return false;
    };
    let Some(b_end) = b_start.checked_add(b_len) else {
        return false;
    };
    a_start < b_end && b_start < a_end
}

fn interval_contains(outer_start: u64, outer_len: u64, inner_start: u64, inner_len: u64) -> bool {
    let Some(outer_end) = outer_start.checked_add(outer_len) else {
        return false;
    };
    let Some(inner_end) = inner_start.checked_add(inner_len) else {
        return false;
    };
    inner_start >= outer_start && inner_end <= outer_end
}

impl ResourceProvenance {
    pub(super) fn build(
        program: &Program,
        entry_preheader: bool,
        const_u32: &HashMap<Value, u32>,
        types: &HashMap<Value, Ty>,
        sgpr_bindings: &[(Value, SgprBinding)],
        readonly_resources: &[ReadOnlyResource],
    ) -> Self {
        let mut has_image_writes_1d = false;
        let mut has_image_writes_non_1d = false;
        let mut has_mem_writes = false;

        for block in &program.blocks {
            for inst in &block.insts {
                let name = inst.name();
                if name.starts_with("image_store") || name.starts_with("image_atomic") {
                    if let Fields::Image { dim, .. } = &inst.fields {
                        if *dim == 0 || *dim == 4 {
                            has_image_writes_1d = true;
                        } else {
                            has_image_writes_non_1d = true;
                        }
                    } else {
                        has_image_writes_1d = true;
                        has_image_writes_non_1d = true;
                    }
                }
                if name.starts_with("global_store")
                    || name.starts_with("buffer_store")
                    || name.starts_with("tbuffer_store")
                    || (name.contains("_atomic") && !name.starts_with("image_"))
                {
                    has_mem_writes = true;
                }
            }
        }

        if readonly_resources.is_empty() {
            return Self {
                has_image_writes_1d,
                has_image_writes_non_1d,
                has_mem_writes,
                sampled_images_disjoint: false,
                image_loads_disjoint: false,
                active_resources: Vec::new(),
                atoms: HashMap::new(),
                copies: HashMap::new(),
                defs: HashMap::new(),
            };
        }

        let sampled_images_disjoint =
            readonly_resources.contains(&ReadOnlyResource::SampledImagesDisjointFromStorageWrites);
        let image_loads_disjoint =
            readonly_resources.contains(&ReadOnlyResource::ImageLoadsDisjointFromStorageWrites);

        let mut declared_root_descs: HashSet<usize> = HashSet::new();
        let mut declared_table_ranges: HashSet<(usize, u32)> = HashSet::new();
        let mut declared_root_ptrs: HashSet<(usize, u32)> = HashSet::new();
        for &res in readonly_resources {
            match res {
                ReadOnlyResource::RootDescriptor { field } => {
                    declared_root_descs.insert(field);
                }
                ReadOnlyResource::TableRange { field, range, .. } => {
                    declared_table_ranges.insert((field, range));
                }
                ReadOnlyResource::RootPointer { field, lo_dword } => {
                    declared_root_ptrs.insert((field, lo_dword));
                }
                ReadOnlyResource::SampledImagesDisjointFromStorageWrites
                | ReadOnlyResource::ImageLoadsDisjointFromStorageWrites => {}
            }
        }

        let mut state: HashMap<Value, ProvState> = HashMap::new();
        let mut copies: HashMap<Value, Value> = HashMap::new();
        let mut defs: HashMap<Value, ScalarDef> = HashMap::new();

        let mut base_groups: HashMap<(usize, u32), u32> = HashMap::new();
        let mut next_group = 1u32;
        {
            let mut base_group = |field: usize, range: u32| -> u32 {
                *base_groups.entry((field, range)).or_insert_with(|| {
                    let id = next_group;
                    next_group += 1;
                    id
                })
            };

            for &(val, binding) in sgpr_bindings {
                match binding {
                    SgprBinding::Descriptor { field, dword }
                        if dword < 4 && declared_root_descs.contains(&field) =>
                    {
                        state.insert(
                            val,
                            ProvState::Known(ProvAtom::RootDescDword { field, dword }),
                        );
                    }
                    SgprBinding::TableLo { field, range }
                        if declared_table_ranges.contains(&(field, range)) =>
                    {
                        let group = base_group(field, range);
                        state.insert(
                            val,
                            ProvState::Known(ProvAtom::TablePtrLo {
                                group,
                                field,
                                range,
                                offset: 0,
                            }),
                        );
                    }
                    SgprBinding::TableHi { field, range }
                        if declared_table_ranges.contains(&(field, range)) =>
                    {
                        let group = base_group(field, range);
                        state.insert(val, ProvState::Known(ProvAtom::TablePtrHi { group }));
                    }
                    SgprBinding::TablePtr32 { field, range }
                        if declared_table_ranges.contains(&(field, range)) =>
                    {
                        state.insert(val, ProvState::Known(ProvAtom::TablePtr32 { field, range }));
                    }
                    SgprBinding::Constant { field, dword } => {
                        if declared_root_ptrs.contains(&(field, dword)) {
                            state.insert(
                                val,
                                ProvState::Known(ProvAtom::RootPtrLo {
                                    field,
                                    lo_dword: dword,
                                }),
                            );
                        } else if let Some(lo_dword) = dword.checked_sub(1)
                            && declared_root_ptrs.contains(&(field, lo_dword))
                        {
                            state.insert(
                                val,
                                ProvState::Known(ProvAtom::RootPtrHi { field, lo_dword }),
                            );
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut step_groups: HashMap<(usize, usize), u32> = HashMap::new();
        let mut step_group = |bi: usize, ii: usize| -> u32 {
            *step_groups.entry((bi, ii)).or_insert_with(|| {
                let id = next_group;
                next_group += 1;
                id
            })
        };

        // Precompute strict 1-to-1 `(s_add_u32 -> s_addc_u32)` pairs so
        // unpaired or shared-SCC adds stay `Bottom` (never `Top`).
        let mut add_producers: HashMap<Value, (usize, usize, Value)> = HashMap::new();
        let mut addc_consumers: HashMap<Value, Vec<(usize, usize)>> = HashMap::new();
        for (bi, block) in program.blocks.iter().enumerate() {
            for (ii, inst) in block.insts.iter().enumerate() {
                let name = inst.name();
                if name == "s_add_u32"
                    && let Fields::Sop { src, .. } = &inst.fields
                    && src.len() >= 2
                    && let Some(dl) = inst
                        .writes
                        .iter()
                        .find_map(|&(r, w)| is_ordinary_scalar(r).then_some(w))
                    && let Some(sv) = inst.write(Reg::Scc)
                {
                    add_producers.insert(sv, (bi, ii, dl));
                } else if name == "s_addc_u32"
                    && let Some(si) = inst.read(Reg::Scc)
                {
                    addc_consumers.entry(si).or_default().push((bi, ii));
                }
            }
        }
        let mut unique_add_pair: HashMap<(usize, usize), (usize, usize, Value, Value)> =
            HashMap::new();
        let mut paired_adds: HashSet<(usize, usize)> = HashSet::new();
        for (sv, &(add_bi, add_ii, dst_lo)) in &add_producers {
            if let Some(consumers) = addc_consumers.get(sv)
                && consumers.len() == 1
            {
                let (addc_bi, addc_ii) = consumers[0];
                let addc_inst = &program.blocks[addc_bi].insts[addc_ii];
                if let Fields::Sop { src, .. } = &addc_inst.fields
                    && src.len() >= 2
                    && let Some(dst_hi) = addc_inst
                        .writes
                        .iter()
                        .find_map(|&(r, w)| is_ordinary_scalar(r).then_some(w))
                {
                    paired_adds.insert((add_bi, add_ii));
                    unique_add_pair.insert((addc_bi, addc_ii), (add_bi, add_ii, dst_lo, dst_hi));
                }
            }
        }

        // Initialize candidate outputs to `Top` for the pruned greatest fixpoint.
        for (bi, block) in program.blocks.iter().enumerate() {
            for phi in &block.phis {
                if is_ordinary_scalar(phi.reg) && !phi.args.is_empty() {
                    state.entry(phi.value).or_insert(ProvState::Top);
                    if !(entry_preheader && bi == 0) {
                        defs.insert(
                            phi.value,
                            ScalarDef::Phi {
                                block: bi,
                                args: phi.args.clone(),
                            },
                        );
                    }
                }
            }
            for (ii, inst) in block.insts.iter().enumerate() {
                let name = inst.name();
                if matches!(
                    name,
                    "s_mov_b32" | "s_mov_b64" | "s_cselect_b32" | "s_cselect_b64"
                ) || name.starts_with("s_load_dword")
                    || (name == "s_add_u32" && paired_adds.contains(&(bi, ii)))
                    || (name == "s_addc_u32" && unique_add_pair.contains_key(&(bi, ii)))
                {
                    for &(reg, w) in &inst.writes {
                        if is_ordinary_scalar(reg) {
                            state.entry(w).or_insert(ProvState::Top);
                        }
                    }
                }
                if matches!(name, "s_mov_b32" | "s_mov_b64")
                    && let Fields::Sop { src, .. } = &inst.fields
                {
                    if name == "s_mov_b32"
                        && let Some(&Operand::Scalar { code, dwords: 1 }) = src.first()
                        && code != NULL
                        && let Some(sv) = inst.read(Reg::S(code))
                        && let [(reg, dv)] = inst.writes.as_slice()
                        && is_ordinary_scalar(*reg)
                    {
                        copies.insert(*dv, sv);
                    } else if name == "s_mov_b64"
                        && let Some(&Operand::Scalar { code, dwords: 2 }) = src.first()
                        && code != NULL
                        && let Some(c_hi) = code.checked_add(1)
                        && let (Some(sv_lo), Some(sv_hi)) =
                            (inst.read(Reg::S(code)), inst.read(Reg::S(c_hi)))
                    {
                        let s_writes: Vec<(u8, Value)> = inst
                            .writes
                            .iter()
                            .filter_map(|&(r, w)| match r {
                                Reg::S(c) if is_ordinary_scalar(r) => Some((c, w)),
                                _ => None,
                            })
                            .collect();
                        if s_writes.len() == 2
                            && s_writes[0].0.checked_add(1) == Some(s_writes[1].0)
                        {
                            copies.insert(s_writes[0].1, sv_lo);
                            copies.insert(s_writes[1].1, sv_hi);
                        }
                    }
                } else if matches!(name, "s_cselect_b32" | "s_cselect_b64")
                    && let Fields::Sop { src, .. } = &inst.fields
                    && src.len() >= 2
                    && let Some(scc_val) = inst.read(Reg::Scc)
                {
                    if name == "s_cselect_b32"
                        && let (
                            Operand::Scalar {
                                code: c0,
                                dwords: 1,
                            },
                            Operand::Scalar {
                                code: c1,
                                dwords: 1,
                            },
                        ) = (src[0], src[1])
                        && c0 != NULL
                        && c1 != NULL
                        && let (Some(v0), Some(v1)) = (inst.read(Reg::S(c0)), inst.read(Reg::S(c1)))
                        && let [(reg, dv)] = inst.writes.as_slice()
                        && is_ordinary_scalar(*reg)
                    {
                        defs.insert(
                            *dv,
                            ScalarDef::Select {
                                scc: scc_val,
                                t: v0,
                                f: v1,
                            },
                        );
                    } else if name == "s_cselect_b64"
                        && let (
                            Operand::Scalar {
                                code: c0,
                                dwords: 2,
                            },
                            Operand::Scalar {
                                code: c1,
                                dwords: 2,
                            },
                        ) = (src[0], src[1])
                        && c0 != NULL
                        && c1 != NULL
                        && let (Some(c0_hi), Some(c1_hi)) = (c0.checked_add(1), c1.checked_add(1))
                        && let (Some(v0_lo), Some(v0_hi), Some(v1_lo), Some(v1_hi)) = (
                            inst.read(Reg::S(c0)),
                            inst.read(Reg::S(c0_hi)),
                            inst.read(Reg::S(c1)),
                            inst.read(Reg::S(c1_hi)),
                        )
                    {
                        let s_writes: Vec<(u8, Value)> = inst
                            .writes
                            .iter()
                            .filter_map(|&(r, w)| match r {
                                Reg::S(c) if is_ordinary_scalar(r) => Some((c, w)),
                                _ => None,
                            })
                            .collect();
                        if s_writes.len() == 2
                            && s_writes[0].0.checked_add(1) == Some(s_writes[1].0)
                        {
                            defs.insert(
                                s_writes[0].1,
                                ScalarDef::Select {
                                    scc: scc_val,
                                    t: v0_lo,
                                    f: v1_lo,
                                },
                            );
                            defs.insert(
                                s_writes[1].1,
                                ScalarDef::Select {
                                    scc: scc_val,
                                    t: v0_hi,
                                    f: v1_hi,
                                },
                            );
                        }
                    }
                }
            }
        }

        let state_of = |st: &HashMap<Value, ProvState>, v: Value| -> ProvState {
            st.get(&v).copied().unwrap_or(ProvState::Bottom)
        };
        let set_state =
            |st: &mut HashMap<Value, ProvState>, v: Value, next: ProvState, ch: &mut bool| {
                let prev = state_of(st, v);
                if prev != next {
                    st.insert(v, next);
                    *ch = true;
                }
            };

        let add_ptr_operand = |inst: &Inst| -> Option<(Value, u32)> {
            let Fields::Sop { src, .. } = &inst.fields else {
                return None;
            };
            if src.len() < 2 {
                return None;
            }
            for (ptr_op, off_op) in [(&src[0], &src[1]), (&src[1], &src[0])] {
                if let Operand::Scalar { code, dwords: 1 } = *ptr_op
                    && code != NULL
                    && let Some(pv) = inst.read(Reg::S(code))
                    && let Some(c) = const_scalar_op(inst, off_op, const_u32, types)
                {
                    return Some((pv, c));
                }
            }
            None
        };

        loop {
            loop {
                let mut changed = false;
                for (bi, block) in program.blocks.iter().enumerate() {
                    for phi in &block.phis {
                        if !is_ordinary_scalar(phi.reg) || phi.args.is_empty() {
                            continue;
                        }
                        let mut next = ProvState::Top;
                        if entry_preheader && bi == 0 {
                            let entry_st = program
                                .inputs
                                .iter()
                                .find(|(reg, _)| *reg == phi.reg)
                                .map_or(ProvState::Bottom, |&(_, v)| state_of(&state, v));
                            next = meet_prov(next, entry_st);
                        }
                        for &arg in &phi.args {
                            next = meet_prov(next, state_of(&state, arg));
                        }
                        set_state(&mut state, phi.value, next, &mut changed);
                    }

                    for (ii, inst) in block.insts.iter().enumerate() {
                        let name = inst.name();
                        if name == "s_mov_b32"
                            && let Fields::Sop { src, .. } = &inst.fields
                        {
                            let Some(&Operand::Scalar { code, dwords: 1 }) = src.first() else {
                                for &(r, w) in &inst.writes {
                                    if is_ordinary_scalar(r) {
                                        set_state(&mut state, w, ProvState::Bottom, &mut changed);
                                    }
                                }
                                continue;
                            };
                            let next = if code != NULL {
                                inst.read(Reg::S(code))
                                    .map_or(ProvState::Bottom, |v| state_of(&state, v))
                            } else {
                                ProvState::Bottom
                            };
                            for &(r, w) in &inst.writes {
                                if is_ordinary_scalar(r) {
                                    set_state(&mut state, w, next, &mut changed);
                                }
                            }
                        } else if name == "s_mov_b64"
                            && let Fields::Sop { src, .. } = &inst.fields
                        {
                            let s_writes: Vec<(u8, Value)> = inst
                                .writes
                                .iter()
                                .filter_map(|&(r, w)| {
                                    is_ordinary_scalar(r).then(|| {
                                        let Reg::S(c) = r else { unreachable!() };
                                        (c, w)
                                    })
                                })
                                .collect();
                            let pair = match src.first() {
                                Some(&Operand::Scalar { code, dwords: 2 }) if code != NULL => {
                                    code.checked_add(1).and_then(|c_hi| {
                                        Some((inst.read(Reg::S(code))?, inst.read(Reg::S(c_hi))?))
                                    })
                                }
                                _ => None,
                            };
                            if s_writes.len() == 2
                                && s_writes[0].0.checked_add(1) == Some(s_writes[1].0)
                                && let Some((sv_lo, sv_hi)) = pair
                            {
                                let n_lo = state_of(&state, sv_lo);
                                let n_hi = state_of(&state, sv_hi);
                                set_state(&mut state, s_writes[0].1, n_lo, &mut changed);
                                set_state(&mut state, s_writes[1].1, n_hi, &mut changed);
                            } else {
                                for &(_, w) in &s_writes {
                                    set_state(&mut state, w, ProvState::Bottom, &mut changed);
                                }
                            }
                        } else if name == "s_cselect_b32"
                            && let Fields::Sop { src, .. } = &inst.fields
                        {
                            let next = if src.len() >= 2
                                && let (
                                    Operand::Scalar {
                                        code: c0,
                                        dwords: 1,
                                    },
                                    Operand::Scalar {
                                        code: c1,
                                        dwords: 1,
                                    },
                                ) = (src[0], src[1])
                                && c0 != NULL
                                && c1 != NULL
                                && let (Some(v0), Some(v1)) =
                                    (inst.read(Reg::S(c0)), inst.read(Reg::S(c1)))
                            {
                                meet_prov(state_of(&state, v0), state_of(&state, v1))
                            } else {
                                ProvState::Bottom
                            };
                            for &(r, w) in &inst.writes {
                                if is_ordinary_scalar(r) {
                                    set_state(&mut state, w, next, &mut changed);
                                }
                            }
                        } else if name == "s_cselect_b64"
                            && let Fields::Sop { src, .. } = &inst.fields
                        {
                            let s_writes: Vec<(u8, Value)> = inst
                                .writes
                                .iter()
                                .filter_map(|&(r, w)| {
                                    is_ordinary_scalar(r).then(|| {
                                        let Reg::S(c) = r else { unreachable!() };
                                        (c, w)
                                    })
                                })
                                .collect();
                            if s_writes.len() == 2
                                && s_writes[0].0.checked_add(1) == Some(s_writes[1].0)
                                && src.len() >= 2
                                && let (
                                    Operand::Scalar {
                                        code: c0,
                                        dwords: 2,
                                    },
                                    Operand::Scalar {
                                        code: c1,
                                        dwords: 2,
                                    },
                                ) = (src[0], src[1])
                                && c0 != NULL
                                && c1 != NULL
                                && let (Some(c0_hi), Some(c1_hi)) =
                                    (c0.checked_add(1), c1.checked_add(1))
                                && let (Some(v0_lo), Some(v0_hi), Some(v1_lo), Some(v1_hi)) = (
                                    inst.read(Reg::S(c0)),
                                    inst.read(Reg::S(c0_hi)),
                                    inst.read(Reg::S(c1)),
                                    inst.read(Reg::S(c1_hi)),
                                )
                            {
                                let n_lo =
                                    meet_prov(state_of(&state, v0_lo), state_of(&state, v1_lo));
                                let n_hi =
                                    meet_prov(state_of(&state, v0_hi), state_of(&state, v1_hi));
                                set_state(&mut state, s_writes[0].1, n_lo, &mut changed);
                                set_state(&mut state, s_writes[1].1, n_hi, &mut changed);
                            } else {
                                for &(_, w) in &s_writes {
                                    set_state(&mut state, w, ProvState::Bottom, &mut changed);
                                }
                            }
                        } else if name == "s_add_u32" {
                            if !paired_adds.contains(&(bi, ii)) {
                                for &(r, w) in &inst.writes {
                                    if is_ordinary_scalar(r) {
                                        set_state(&mut state, w, ProvState::Bottom, &mut changed);
                                    }
                                }
                            }
                        } else if name == "s_addc_u32" {
                            if let Some(&(add_bi, add_ii, dst_lo, dst_hi)) =
                                unique_add_pair.get(&(bi, ii))
                            {
                                let lo_op = add_ptr_operand(&program.blocks[add_bi].insts[add_ii]);
                                let hi_op = add_ptr_operand(inst);
                                let mut waiting = false;
                                let mut resolved = None;
                                if let (Some((pv_lo, c_lo)), Some((pv_hi, c_hi))) = (lo_op, hi_op) {
                                    match (state_of(&state, pv_lo), state_of(&state, pv_hi)) {
                                        (ProvState::Bottom, _) | (_, ProvState::Bottom) => {}
                                        (
                                            ProvState::Known(ProvAtom::TablePtrLo {
                                                group: g1,
                                                field,
                                                range,
                                                offset,
                                            }),
                                            ProvState::Known(ProvAtom::TablePtrHi { group: g2 }),
                                        ) if g1 == g2 => {
                                            let delta = (u64::from(c_hi) << 32) | u64::from(c_lo);
                                            if let Some(new_off) = offset.checked_add(delta) {
                                                resolved = Some((
                                                    step_group(bi, ii),
                                                    field,
                                                    range,
                                                    new_off,
                                                ));
                                            }
                                        }
                                        (
                                            ProvState::Top,
                                            ProvState::Top
                                            | ProvState::Known(ProvAtom::TablePtrHi { .. }),
                                        )
                                        | (
                                            ProvState::Known(ProvAtom::TablePtrLo { .. }),
                                            ProvState::Top,
                                        ) => {
                                            waiting = true;
                                        }
                                        _ => {}
                                    }
                                }
                                if let Some((ng, field, range, new_off)) = resolved {
                                    set_state(
                                        &mut state,
                                        dst_lo,
                                        ProvState::Known(ProvAtom::TablePtrLo {
                                            group: ng,
                                            field,
                                            range,
                                            offset: new_off,
                                        }),
                                        &mut changed,
                                    );
                                    set_state(
                                        &mut state,
                                        dst_hi,
                                        ProvState::Known(ProvAtom::TablePtrHi { group: ng }),
                                        &mut changed,
                                    );
                                } else if !waiting {
                                    set_state(&mut state, dst_lo, ProvState::Bottom, &mut changed);
                                    set_state(&mut state, dst_hi, ProvState::Bottom, &mut changed);
                                }
                            } else {
                                for &(r, w) in &inst.writes {
                                    if is_ordinary_scalar(r) {
                                        set_state(&mut state, w, ProvState::Bottom, &mut changed);
                                    }
                                }
                            }
                        } else if name.starts_with("s_load_dword")
                            && let Fields::Smem {
                                data,
                                base: Operand::Scalar { code, dwords: 2 },
                                offset,
                                soffset,
                                ..
                            } = &inst.fields
                        {
                            let mut waiting = false;
                            let mut loaded_field_off: Option<(usize, u32, u64)> = None;
                            if *code != NULL
                                && let Some(c_hi) = code.checked_add(1)
                                && let (Some(b_lo), Some(b_hi)) =
                                    (inst.read(Reg::S(*code)), inst.read(Reg::S(c_hi)))
                                && let Some(soff) = const_scalar_op(inst, soffset, const_u32, types)
                            {
                                match (state_of(&state, b_lo), state_of(&state, b_hi)) {
                                    (ProvState::Bottom, _) => {}
                                    (
                                        ProvState::Known(ProvAtom::TablePtr32 { field, range }),
                                        _,
                                    ) if const_u32.contains_key(&b_hi) => {
                                        let imm_aligned = i128::from(*offset & !3);
                                        let soff_aligned = i128::from(soff & !3);
                                        let eff = imm_aligned + soff_aligned;
                                        if eff >= 0
                                            && let Ok(eff_u64) = u64::try_from(eff)
                                        {
                                            loaded_field_off = Some((field, range, eff_u64));
                                        }
                                    }
                                    (
                                        ProvState::Known(ProvAtom::TablePtrLo {
                                            group: g1,
                                            field,
                                            range,
                                            offset: base_off,
                                        }),
                                        ProvState::Known(ProvAtom::TablePtrHi { group: g2 }),
                                    ) if g1 == g2 => {
                                        let imm_aligned = i128::from(*offset & !3);
                                        let soff_aligned = i128::from(soff & !3);
                                        let eff =
                                            i128::from(base_off & !3) + imm_aligned + soff_aligned;
                                        if eff >= 0
                                            && let Ok(eff_u64) = u64::try_from(eff)
                                        {
                                            loaded_field_off = Some((field, range, eff_u64));
                                        }
                                    }
                                    (
                                        ProvState::Top,
                                        ProvState::Top
                                        | ProvState::Known(ProvAtom::TablePtrHi { .. }),
                                    ) => {
                                        waiting = true;
                                    }
                                    (ProvState::Top, _) if const_u32.contains_key(&b_hi) => {
                                        waiting = true;
                                    }
                                    (
                                        ProvState::Known(ProvAtom::TablePtrLo { .. }),
                                        ProvState::Top,
                                    ) => {
                                        waiting = true;
                                    }
                                    _ => {}
                                }
                            }
                            if !waiting {
                                let smem_dst_base = match data {
                                    Some(Operand::Scalar { code, .. }) if *code != NULL => {
                                        Some(*code)
                                    }
                                    _ => None,
                                };
                                for &(reg, w) in &inst.writes {
                                    if !is_ordinary_scalar(reg) {
                                        continue;
                                    }
                                    let next =
                                        if let (Some(dst_base), Some((field, range, eff_u64))) =
                                            (smem_dst_base, loaded_field_off)
                                            && let Reg::S(c) = reg
                                            && let Some(k) = c.checked_sub(dst_base)
                                        {
                                            eff_u64.checked_add(4 * u64::from(k)).map_or(
                                                ProvState::Bottom,
                                                |byte_offset| {
                                                    ProvState::Known(ProvAtom::TableDescDword {
                                                        field,
                                                        range,
                                                        byte_offset,
                                                    })
                                                },
                                            )
                                        } else {
                                            ProvState::Bottom
                                        };
                                    set_state(&mut state, w, next, &mut changed);
                                }
                            }
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
            let mut cleared_top = false;
            for val in state.values_mut() {
                if *val == ProvState::Top {
                    *val = ProvState::Bottom;
                    cleared_top = true;
                }
            }
            if !cleared_top {
                break;
            }
        }

        let atoms: HashMap<Value, ProvAtom> = state
            .into_iter()
            .filter_map(|(v, s)| match s {
                ProvState::Known(atom) => Some((v, atom)),
                ProvState::Top | ProvState::Bottom => None,
            })
            .collect();

        // Defensive self-write revocation via conservative may-derive taint.
        let mut may_derive: HashMap<Value, HashSet<usize>> = HashMap::new();
        for &(val, binding) in sgpr_bindings {
            for (idx, &res) in readonly_resources.iter().enumerate() {
                let hit = match (res, binding) {
                    (
                        ReadOnlyResource::RootDescriptor { field: rf },
                        SgprBinding::Descriptor { field, .. },
                    ) => rf == field,
                    (
                        ReadOnlyResource::RootPointer {
                            field: rf,
                            lo_dword,
                        },
                        SgprBinding::Constant { field, dword },
                    ) => rf == field && (dword == lo_dword || dword == lo_dword + 1),
                    _ => false,
                };
                if hit {
                    may_derive.entry(val).or_default().insert(idx);
                }
            }
        }
        for block in &program.blocks {
            for inst in &block.insts {
                if !inst.name().starts_with("s_load_dword") {
                    continue;
                }
                for &(_, w) in &inst.writes {
                    if let Some(ProvAtom::TableDescDword {
                        field,
                        range,
                        byte_offset,
                    }) = atoms.get(&w)
                    {
                        for (idx, &res) in readonly_resources.iter().enumerate() {
                            if let ReadOnlyResource::TableRange {
                                field: rf,
                                range: rr,
                                offset,
                                bytes,
                            } = res
                                && rf == *field
                                && rr == *range
                                && intervals_overlap(
                                    *byte_offset,
                                    4,
                                    u64::from(offset),
                                    u64::from(bytes),
                                )
                            {
                                may_derive.entry(w).or_default().insert(idx);
                            }
                        }
                    }
                }
            }
        }
        loop {
            let mut changed = false;
            for (bi, block) in program.blocks.iter().enumerate() {
                for phi in &block.phis {
                    if phi.reg == Reg::Scc || is_exec_reg(phi.reg) {
                        continue;
                    }
                    let mut extra = Vec::new();
                    if entry_preheader
                        && bi == 0
                        && let Some(&(_, ev)) = program.inputs.iter().find(|(r, _)| *r == phi.reg)
                        && let Some(set) = may_derive.get(&ev)
                    {
                        extra.extend(set.iter().copied());
                    }
                    for &arg in &phi.args {
                        if let Some(set) = may_derive.get(&arg) {
                            extra.extend(set.iter().copied());
                        }
                    }
                    if !extra.is_empty() {
                        let dst = may_derive.entry(phi.value).or_default();
                        for idx in extra {
                            changed |= dst.insert(idx);
                        }
                    }
                }
                for inst in &block.insts {
                    if !matches!(
                        &inst.fields,
                        Fields::Sop { .. } | Fields::Valu(_) | Fields::Ds { .. }
                    ) {
                        continue;
                    }
                    let mut extra = Vec::new();
                    for &(r, rv) in &inst.reads {
                        if r == Reg::Scc || is_exec_reg(r) || r == Reg::S(M0) {
                            continue;
                        }
                        if let Some(set) = may_derive.get(&rv) {
                            extra.extend(set.iter().copied());
                        }
                    }
                    if !extra.is_empty() {
                        for &(w_reg, wv) in &inst.writes {
                            if w_reg == Reg::Scc || is_exec_reg(w_reg) {
                                continue;
                            }
                            let dst = may_derive.entry(wv).or_default();
                            for idx in &extra {
                                changed |= dst.insert(*idx);
                            }
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        let mut revoked = vec![false; readonly_resources.len()];
        let mut revoke_reg = |inst: &Inst, reg: Reg| {
            if let Some(val) = inst.read(reg)
                && let Some(set) = may_derive.get(&val)
            {
                for &idx in set {
                    revoked[idx] = true;
                }
            }
        };
        for block in &program.blocks {
            for inst in &block.insts {
                let name = inst.name();
                if name.starts_with("image_store") || name.starts_with("image_atomic") {
                    if let Fields::Image {
                        rsrc: Operand::Scalar { code, dwords },
                        ..
                    } = &inst.fields
                    {
                        for k in 0..*dwords {
                            if let Some(c) = code.checked_add(k) {
                                revoke_reg(inst, Reg::S(c));
                            }
                        }
                    }
                } else if name.starts_with("buffer_store")
                    || name.starts_with("tbuffer_store")
                    || name.starts_with("buffer_atomic")
                {
                    if let Fields::Buffer {
                        rsrc: Operand::Scalar { code, dwords },
                        ..
                    } = &inst.fields
                    {
                        for k in 0..*dwords {
                            if let Some(c) = code.checked_add(k) {
                                revoke_reg(inst, Reg::S(c));
                            }
                        }
                    }
                } else if (name.starts_with("global_store") || name.starts_with("global_atomic"))
                    && let Fields::Flat { addr, saddr, .. } = &inst.fields
                {
                    if let Some(Operand::Scalar { code, dwords }) = saddr
                        && *code != NULL
                    {
                        for k in 0..*dwords {
                            if let Some(c) = code.checked_add(k) {
                                revoke_reg(inst, Reg::S(c));
                            }
                        }
                    }
                    if let Some(Operand::Vector { reg, dwords }) = addr {
                        for k in 0..*dwords {
                            if let Some(r) = reg.checked_add(k) {
                                revoke_reg(inst, Reg::V(r));
                            }
                        }
                    }
                }
            }
        }

        let active_resources: Vec<ReadOnlyResource> = readonly_resources
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(idx, res)| (!revoked[idx]).then_some(res))
            .collect();

        Self {
            has_image_writes_1d,
            has_image_writes_non_1d,
            has_mem_writes,
            sampled_images_disjoint,
            image_loads_disjoint,
            active_resources,
            atoms,
            copies,
            defs,
        }
    }

    fn unwrap_copy(&self, mut v: Value) -> Value {
        for _ in 0..32 {
            match self.copies.get(&v) {
                Some(&next) if next != v => v = next,
                _ => break,
            }
        }
        v
    }

    fn check_tuple(
        &self,
        raw_vals: &[Value],
        check_leaves: &dyn Fn(&[ProvAtom]) -> bool,
        visiting: &mut HashSet<Vec<Value>>,
        budget: &mut usize,
    ) -> bool {
        if *budget == 0 {
            return false;
        }
        *budget -= 1;

        let vals: Vec<Value> = raw_vals.iter().map(|&v| self.unwrap_copy(v)).collect();
        if vals.iter().all(|v| self.atoms.contains_key(v)) {
            let leaves: Vec<ProvAtom> = vals.iter().map(|v| self.atoms[v]).collect();
            return check_leaves(&leaves);
        }

        if visiting.len() >= 12 || !visiting.insert(vals.clone()) {
            return false;
        }

        let ok = if let Some(sel_scc) = vals.iter().find_map(|v| match self.defs.get(v) {
            Some(ScalarDef::Select { scc, .. }) => Some(*scc),
            _ => None,
        }) {
            let mut t_arm = Vec::with_capacity(vals.len());
            let mut f_arm = Vec::with_capacity(vals.len());
            for &v in &vals {
                match self.defs.get(&v) {
                    Some(ScalarDef::Select { scc, t, f }) if *scc == sel_scc => {
                        t_arm.push(*t);
                        f_arm.push(*f);
                    }
                    _ => {
                        t_arm.push(v);
                        f_arm.push(v);
                    }
                }
            }
            self.check_tuple(&t_arm, check_leaves, visiting, budget)
                && self.check_tuple(&f_arm, check_leaves, visiting, budget)
        } else if let Some((phi_block, n_args)) = vals.iter().find_map(|v| match self.defs.get(v) {
            Some(ScalarDef::Phi { block, args }) => Some((*block, args.len())),
            _ => None,
        }) {
            if n_args == 0 {
                false
            } else {
                (0..n_args).all(|j| {
                    let mut arm = Vec::with_capacity(vals.len());
                    for &v in &vals {
                        match self.defs.get(&v) {
                            Some(ScalarDef::Phi { block, args })
                                if *block == phi_block && args.len() == n_args =>
                            {
                                arm.push(args[j]);
                            }
                            _ => arm.push(v),
                        }
                    }
                    self.check_tuple(&arm, check_leaves, visiting, budget)
                })
            }
        } else {
            false
        };

        visiting.remove(&vals);
        ok
    }

    fn leaves_in_table_range(&self, leaves: &[ProvAtom]) -> bool {
        let Some(&ProvAtom::TableDescDword {
            field,
            range,
            byte_offset,
        }) = leaves.first()
        else {
            return false;
        };
        let contiguous = leaves.iter().enumerate().all(|(k, &atom)| {
            matches!(
                atom,
                ProvAtom::TableDescDword {
                    field: f,
                    range: r,
                    byte_offset: off,
                } if f == field
                    && r == range
                    && Some(off) == byte_offset.checked_add(4 * (k as u64))
            )
        });
        if !contiguous {
            return false;
        }
        let len_bytes = 4 * (leaves.len() as u64);
        self.active_resources.iter().any(|&res| {
            matches!(
                res,
                ReadOnlyResource::TableRange {
                    field: rf,
                    range: rr,
                    offset,
                    bytes,
                } if rf == field
                    && rr == range
                    && interval_contains(
                        u64::from(offset),
                        u64::from(bytes),
                        byte_offset,
                        len_bytes,
                    )
            )
        })
    }

    pub(super) fn is_readonly_mimg(
        &self,
        inst: &Inst,
        mimg_op: super::MimgOp,
        dim: u8,
        rsrc: &Operand,
    ) -> bool {
        let is_1d = dim == 0 || dim == 4;
        let poisoned = if is_1d {
            self.has_image_writes_1d
        } else {
            self.has_image_writes_non_1d
        };
        if !poisoned {
            return true;
        }
        match mimg_op {
            super::MimgOp::GetLod | super::MimgOp::GetResinfo => return true,
            super::MimgOp::Sample(_) | super::MimgOp::Gather4(_)
                if self.sampled_images_disjoint =>
            {
                return true;
            }
            super::MimgOp::Load { .. } if self.image_loads_disjoint => return true,
            _ => {}
        }
        let Operand::Scalar { code, dwords } = *rsrc else {
            return false;
        };
        if code == NULL || !matches!(dwords, 4 | 8) {
            return false;
        }
        let mut vals = Vec::with_capacity(usize::from(dwords));
        for k in 0..dwords {
            let Some(c) = code.checked_add(k) else {
                return false;
            };
            let Some(v) = inst.read(Reg::S(c)) else {
                return false;
            };
            vals.push(v);
        }
        let mut visiting = HashSet::new();
        let mut budget = 64usize;
        self.check_tuple(
            &vals,
            &|leaves| self.leaves_in_table_range(leaves),
            &mut visiting,
            &mut budget,
        )
    }

    pub(super) fn is_readonly_buffer(&self, inst: &Inst, rsrc: &Operand) -> bool {
        if !self.has_mem_writes {
            return true;
        }
        let Operand::Scalar { code, dwords: 4 } = *rsrc else {
            return false;
        };
        if code == NULL {
            return false;
        }
        let mut vals = Vec::with_capacity(4);
        for k in 0..4u8 {
            let Some(c) = code.checked_add(k) else {
                return false;
            };
            let Some(v) = inst.read(Reg::S(c)) else {
                return false;
            };
            vals.push(v);
        }
        let mut visiting = HashSet::new();
        let mut budget = 64usize;
        self.check_tuple(
            &vals,
            &|leaves| {
                if let Some(&ProvAtom::RootDescDword { field, dword: 0 }) = leaves.first() {
                    let is_root_desc = leaves.iter().enumerate().all(|(k, &atom)| {
                        matches!(
                            atom,
                            ProvAtom::RootDescDword { field: f, dword }
                                if f == field && dword == k as u32
                        )
                    });
                    if is_root_desc
                        && self
                            .active_resources
                            .contains(&ReadOnlyResource::RootDescriptor { field })
                    {
                        return true;
                    }
                }
                self.leaves_in_table_range(leaves)
            },
            &mut visiting,
            &mut budget,
        )
    }

    pub(super) fn is_readonly_global(&self, inst: &Inst, saddr: Option<&Operand>) -> bool {
        if !self.has_mem_writes {
            return true;
        }
        let Some(&Operand::Scalar { code, dwords: 2 }) = saddr else {
            return false;
        };
        if code == NULL {
            return false;
        }
        let Some(c_hi) = code.checked_add(1) else {
            return false;
        };
        let (Some(lo), Some(hi)) = (inst.read(Reg::S(code)), inst.read(Reg::S(c_hi))) else {
            return false;
        };
        let mut visiting = HashSet::new();
        let mut budget = 64usize;
        self.check_tuple(
            &[lo, hi],
            &|leaves| {
                matches!(
                    leaves,
                    [
                        ProvAtom::RootPtrLo { field, lo_dword },
                        ProvAtom::RootPtrHi {
                            field: f2,
                            lo_dword: d2,
                        },
                    ] if field == f2
                        && lo_dword == d2
                        && self.active_resources.contains(&ReadOnlyResource::RootPointer {
                            field: *field,
                            lo_dword: *lo_dword,
                        })
                )
            },
            &mut visiting,
            &mut budget,
        )
    }
}
