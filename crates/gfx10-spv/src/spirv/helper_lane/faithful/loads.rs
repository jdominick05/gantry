//! Read-only image, buffer/global, and scratch load/store faithfulness checks.

use super::super::super::alu_spec::Ty;
use super::super::super::memory_helpers::{GlobalOp, MubufOp, parse_global};
use super::super::super::typed_buffer::mubuf_op;
use super::super::super::{ImageShape, MimgOp, parse_mimg};
use super::meta::FaithfulMeta;
use super::operands::{coord_half_need, scalar_data_ok};
use super::types::{HalfFaithful, HelperFaithful};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Inst, Reg, Value};

/// Check VGPR/SGPR operands for a read-only `image_*` instruction
/// (`image_sample*`, `image_gather4*`, `image_load*`, `image_get_lod`,
/// `image_get_resinfo`). `image_get_lod` and `image_get_resinfo` never read
/// texel memory and are exempt from `!has_image_writes`.
pub(super) fn image_load_operands_faithful(
    meta: &FaithfulMeta<'_>,
    site: (usize, usize),
    inst: &Inst,
    state: &HelperFaithful,
    exec_m: Option<Value>,
) -> bool {
    let name = inst.name();
    let Some(mimg_op) = parse_mimg(name) else {
        return false;
    };
    if !matches!(
        mimg_op,
        MimgOp::Sample(_)
            | MimgOp::Gather4(_)
            | MimgOp::Load { .. }
            | MimgOp::GetLod
            | MimgOp::GetResinfo
    ) {
        return false;
    }
    let Fields::Image {
        addr,
        rsrc,
        sampler,
        dim,
        unorm,
        a16,
        tfe,
        lwe,
        cache,
        ..
    } = &inst.fields
    else {
        return false;
    };
    if *tfe
        || *lwe
        || cache.slc
        || !meta
            .resource_prov
            .is_readonly_mimg(inst, mimg_op, *dim, rsrc)
    {
        return false;
    }
    let desc_ok = |op: &Operand, is_sampler: bool| match *op {
        Operand::Scalar { code, dwords: 4 }
            if is_sampler
                && (meta.static_sampler_sites.contains_key(&site)
                    || meta.static_sampler_groups.contains_key(&code)) =>
        {
            true
        }
        Operand::Scalar { code, dwords } => (0..dwords).all(|k| {
            code.checked_add(k)
                .and_then(|c| inst.read(Reg::S(c)))
                .is_some_and(|v| !meta.readlane_tainted.contains(&v) && state.is_full_at(v, site.0))
        }),
        _ => false,
    };
    if !desc_ok(rsrc, false) || !sampler.as_ref().is_none_or(|s| desc_ok(s, true)) {
        return false;
    }
    let shape = if u32::from(*dim) == super::super::super::IMAGE_DIM_CUBE {
        if !mimg_op.allows_cube() || *unorm {
            return false;
        }
        ImageShape::Cube
    } else if let Some(shape) = ImageShape::from_mimg_dim(*dim) {
        shape
    } else {
        return false;
    };
    let mimg_coords_u8 = shape.mimg_coords();
    let mimg_coords = usize::from(mimg_coords_u8);
    let has_trailing = matches!(mimg_op, MimgOp::Sample(mods) | MimgOp::Gather4(mods) if mods.lod || mods.clamp)
        || matches!(mimg_op, MimgOp::Load { mip: true });
    // Compute how many leading non-coord VGPRs precede the packed coords:
    // - Sample/Gather4: offset, bias, compare, 2*grad_dwords (`mods.g16` packs
    //   derivatives independently of `*a16` on GFX10.3/RDNA2).
    // - Load / LoadMip / GetLod: coords start at 0 (`a16` packs coords + mip).
    // - GetResinfo: single mip VGPR at 0 (`LO` only when `*a16`).
    let (grad_start, grad_dwords_per_axis, g16_odd_grad, coord_start, coord_dwords) = match mimg_op
    {
        MimgOp::Sample(mods) | MimgOp::Gather4(mods) => {
            let whole =
                usize::from(mods.offset) + usize::from(mods.bias) + usize::from(mods.compare);
            let mimg_grads = if mods.grad {
                shape.mimg_grad_components()
            } else {
                0
            };
            let grad_per_axis = usize::from(if mods.g16 {
                mimg_grads.div_ceil(2)
            } else {
                mimg_grads
            });
            let start = whole + 2 * grad_per_axis;
            let count = if *a16 {
                mimg_coords.div_ceil(2)
            } else {
                mimg_coords
            };
            (
                whole,
                grad_per_axis,
                mods.g16 && mimg_grads % 2 == 1,
                start,
                count,
            )
        }
        MimgOp::GetLod | MimgOp::Load { .. } => (
            0,
            0,
            false,
            0,
            if *a16 {
                mimg_coords.div_ceil(2)
            } else {
                mimg_coords
            },
        ),
        MimgOp::GetResinfo => (0, 0, false, 0, 0),
        _ => return false,
    };
    // Gather all VGPR registers from `addr` in order.
    let mut addr_regs = Vec::new();
    for op in addr {
        if let Operand::Vector { reg, dwords } = *op {
            for k in 0..dwords {
                addr_regs.push(reg + k);
            }
        } else {
            return false;
        }
    }
    let implicit_lod = matches!(mimg_op, MimgOp::GetLod)
        || matches!(mimg_op, MimgOp::Sample(m) if m.is_implicit_lod());
    let mut coord_reqs: Vec<(Value, HalfFaithful)> = Vec::new();
    for (idx, &vr) in addr_regs.iter().enumerate() {
        let is_coord = idx >= coord_start && idx < coord_start + coord_dwords;
        let is_g16_lo_only = g16_odd_grad
            && (idx == grad_start + grad_dwords_per_axis - 1
                || idx == grad_start + 2 * grad_dwords_per_axis - 1);
        let need = if matches!(mimg_op, MimgOp::GetResinfo) {
            if *a16 && idx == 0 {
                HalfFaithful::LO
            } else {
                HalfFaithful::FULL
            }
        } else if is_g16_lo_only {
            HalfFaithful::LO
        } else if is_coord {
            coord_half_need(*a16, mimg_coords_u8, has_trailing, idx - coord_start)
        } else if *a16 && has_trailing && idx == coord_start + coord_dwords {
            HalfFaithful::LO
        } else {
            HalfFaithful::FULL
        };
        let Some(v) = inst.read(Reg::V(vr)) else {
            return false;
        };
        if meta.readlane_tainted.contains(&v) {
            return false;
        }
        if is_coord && implicit_lod {
            coord_reqs.push((v, need));
        } else if !state.has_at(v, need, site.0)
            && !exec_m.is_some_and(|m| state.is_faithful_on_at(v, need, m, meta.wqm, site.0))
        {
            return false;
        }
    }
    if coord_reqs.is_empty()
        || coord_reqs
            .iter()
            .all(|&(v, need)| state.has_at(v, need, site.0))
    {
        return true;
    }
    let Some(m) = exec_m else {
        return false;
    };
    let coords_on = |q: Value| {
        coord_reqs
            .iter()
            .all(|&(v, need)| state.is_faithful_on_at(v, need, q, meta.wqm, site.0))
    };
    meta.wqm
        .enclosing_quad_uniform(m, &state.masks)
        .is_some_and(coords_on)
        || meta.wqm.quad_uniform.iter().any(|&q| {
            state.is_mask(q)
                && (!meta.program.wave64
                    || meta
                        .wqm
                        .pair_hi
                        .get(&q)
                        .is_some_and(|hi| state.is_mask(*hi)))
                && state.mask_sub_of(m, q, meta.wqm)
                && coords_on(q)
        })
}

pub(super) fn mem_load_vgpr_write_shape(
    inst: &Inst,
    vreg: u8,
    default_shape: (HalfFaithful, bool),
) -> (HalfFaithful, bool) {
    let Some(op) = super::super::super::typed_buffer::parse_typed_buffer(inst.name()) else {
        return default_shape;
    };
    if op.store || !op.d16 {
        return default_shape;
    }
    let Fields::Buffer {
        data: Some(Operand::Vector { reg, .. }),
        ..
    } = &inst.fields
    else {
        return default_shape;
    };
    match op.comps {
        1 => (HalfFaithful::from_high(op.d16_hi), true),
        3 if vreg == *reg + 1 => (HalfFaithful::LO, true),
        _ => (HalfFaithful::FULL, false),
    }
}

/// Checks a read-only `global_load*`, `buffer_load*`, or `tbuffer_load*`
/// instruction when `has_mem_writes == false` (or when targeting an immutable
/// `.rodata` island via `pc_rel`), returning `(ops_ok, d16_write_shape)`.
pub(super) fn mem_load_faithful(
    meta: &FaithfulMeta<'_>,
    site: (usize, usize),
    inst: &Inst,
    get_val: &dyn Fn(Value) -> HalfFaithful,
) -> Option<(bool, (HalfFaithful, bool))> {
    let name = inst.name();
    let is_rodata = meta.pc_rel.is_rodata_mem_load(site);
    if name.starts_with("global_load") {
        let _ = parse_global(name)
            .filter(|op| matches!(op, GlobalOp::LoadDwords(_) | GlobalOp::LoadSubword(_)))?;
        let Fields::Flat { addr, saddr, .. } = &inst.fields else {
            return Some((false, (HalfFaithful::FULL, false)));
        };
        if !is_rodata && !meta.resource_prov.is_readonly_global(inst, saddr.as_ref()) {
            return Some((false, (HalfFaithful::FULL, false)));
        }
        let saddr_ok = saddr.as_ref().is_none_or(|op| {
            scalar_data_ok(
                inst,
                op,
                &meta.readlane_tainted,
                &meta.types,
                get_val,
                false,
            )
        });
        let vaddr_ok = addr.is_some_and(|op| match op {
            Operand::Vector { reg, dwords } => (0..dwords).all(|k| {
                inst.read(Reg::V(reg + k))
                    .is_some_and(|v| !meta.readlane_tainted.contains(&v) && get_val(v).is_full())
            }),
            _ => false,
        });
        return Some((saddr_ok && vaddr_ok, (HalfFaithful::FULL, false)));
    }
    if name.starts_with("buffer_load") || name.starts_with("tbuffer_load") {
        let Fields::Buffer {
            addr,
            rsrc,
            soffset,
            offen,
            idxen,
            tfe,
            lds,
            ..
        } = &inst.fields
        else {
            return Some((false, (HalfFaithful::FULL, false)));
        };
        if *tfe || *lds || (!is_rodata && !meta.resource_prov.is_readonly_buffer(inst, rsrc)) {
            return Some((false, (HalfFaithful::FULL, false)));
        }
        let write_shape = match mubuf_op(inst) {
            Some(MubufOp::LoadSubwordD16 { high, .. }) => (HalfFaithful::from_high(high), true),
            _ => (HalfFaithful::FULL, false),
        };
        let rsrc_ok = scalar_data_ok(
            inst,
            rsrc,
            &meta.readlane_tainted,
            &meta.types,
            get_val,
            false,
        );
        let soffset_ok = scalar_data_ok(
            inst,
            soffset,
            &meta.readlane_tainted,
            &meta.types,
            get_val,
            false,
        );
        let addr_ok = (!*offen && !*idxen)
            || match *addr {
                Operand::Vector { reg, dwords } => (0..dwords).all(|k| {
                    inst.read(Reg::V(reg + k)).is_some_and(|v| {
                        !meta.readlane_tainted.contains(&v) && get_val(v).is_full()
                    })
                }),
                Operand::Const(128) => true,
                Operand::Scalar { code, .. } if code == NULL => true,
                _ => false,
            };
        return Some((rsrc_ok && soffset_ok && addr_ok, write_shape));
    }
    None
}

fn flat_scratch_operand_ok(
    meta: &FaithfulMeta<'_>,
    inst: &Inst,
    op: Operand,
    get_val: &dyn Fn(Value) -> HalfFaithful,
    allow_null_scalar: bool,
) -> bool {
    match op {
        Operand::Scalar { code, .. } if allow_null_scalar && code == NULL => true,
        Operand::Vector { reg, dwords } => (0..dwords).all(|k| {
            inst.read(Reg::V(reg + k))
                .is_some_and(|v| !meta.readlane_tainted.contains(&v) && get_val(v).is_full())
        }),
        _ => scalar_data_ok(
            inst,
            &op,
            &meta.readlane_tainted,
            &meta.types,
            get_val,
            false,
        ),
    }
}

pub(super) fn scratch_store_operands_ok(
    meta: &FaithfulMeta<'_>,
    inst: &Inst,
    get_val: &dyn Fn(Value) -> HalfFaithful,
) -> bool {
    let Fields::Flat {
        addr, data, saddr, ..
    } = &inst.fields
    else {
        return false;
    };
    addr.as_ref()
        .is_none_or(|&op| flat_scratch_operand_ok(meta, inst, op, get_val, false))
        && saddr
            .as_ref()
            .is_none_or(|&op| flat_scratch_operand_ok(meta, inst, op, get_val, true))
        && data
            .as_ref()
            .is_some_and(|&op| flat_scratch_operand_ok(meta, inst, op, get_val, false))
}

pub(super) fn scratch_load_operands_ok(
    meta: &FaithfulMeta<'_>,
    inst: &Inst,
    get_val: &dyn Fn(Value) -> HalfFaithful,
) -> bool {
    let Fields::Flat { addr, saddr, .. } = &inst.fields else {
        return false;
    };
    addr.as_ref()
        .is_none_or(|&op| flat_scratch_operand_ok(meta, inst, op, get_val, false))
        && saddr
            .as_ref()
            .is_none_or(|&op| flat_scratch_operand_ok(meta, inst, op, get_val, true))
}

pub(super) fn is_mask_value(meta: &FaithfulMeta<'_>, v: Value) -> bool {
    meta.types.get(&v).copied() == Some(Ty::Bool) || meta.mask_high.contains(&v)
}
