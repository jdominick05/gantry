//! Backward per-half liveness (`HalfMask { LO, HI, FULL }`) over VGPR SSA values.
//!
//! When a non-accumulator partial-half write runs under all-active `EXEC` (no
//! DPP) and its untouched 16-bit half is provably dead (overwritten before any
//! read or never read), the kept half cannot affect any observable bit.
//! Callers use [`HalfLive::kept_half_dead`] / [`HalfLive::kept_half_dead_write`]
//! to substitute `0` instead of reading `old_dst`, and to exempt the write
//! from `#351` (`undefined input register`) and `bary_tainted` (`raw barycentric
//! read`) taint propagation while keeping live-kept-half checks and true
//! accumulators strictly enforced.

use super::exec::{dpp_of, reads_old_destination_reg};
use super::half::{F16Op, HalfOp, half_op};
use super::memory_helpers::{LdsKind, lds_access};
use super::typed_buffer::{buffer_d16_kept_reg, mubuf_op};
use super::{CompareKind, ImageShape, MimgOp, compare_spec, parse_mimg};
use crate::gfx10::{Fields, Operand, Valu};
use crate::ir::{Inst, Program, Reg, Value};
use std::collections::{HashMap, HashSet};

/// Which 16-bit halves of a 32-bit VGPR value may be observed downstream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(super) struct HalfMask(u8);

impl HalfMask {
    pub(super) const NONE: Self = Self(0);
    pub(super) const LO: Self = Self(1);
    pub(super) const HI: Self = Self(2);
    pub(super) const FULL: Self = Self(3);

    pub(super) fn from_high(high: bool) -> Self {
        if high { Self::HI } else { Self::LO }
    }

    pub(super) fn from_lo_hi(lo: bool, hi: bool) -> Self {
        Self(u8::from(lo) | (u8::from(hi) << 1))
    }

    pub(super) fn raw(self) -> u8 {
        self.0
    }

    pub(super) fn contains(self, need: Self) -> bool {
        (self.0 & need.0) == need.0
    }

    pub(super) fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub(super) fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub(super) fn intersect(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }
}

/// Returns `Some(written_high)` if `inst` is a non-accumulator partial-half
/// write to `Reg::V(reg)` (with no DPP) that writes only half `written_high`
/// and preserves only `!written_high` from `old_dst`.
///
/// Explicitly excludes accumulators (`v_fmac_*`, `v_mac_*`, `v_pk_fmac_f16`),
/// SDWA byte writes (`BYTE_0..3` preserve the other byte of the same half),
/// full-dword writes, and cross-lane / relative moves.
pub(super) fn partial_write_half(inst: &Inst, reg: u8) -> Option<bool> {
    if dpp_of(inst).is_some() {
        return None;
    }
    let name = inst.name();
    if matches!(
        name,
        "v_fmac_f32"
            | "v_fmac_legacy_f32"
            | "v_mac_f32"
            | "v_fmac_f16"
            | "v_pk_fmac_f16"
            | "v_dot2c_f32_f16"
            | "v_dot4c_i32_i8"
    ) {
        return None;
    }
    if let Fields::Valu(v) = &inst.fields {
        let writes_reg = matches!(v.dst, Some(Operand::Vector { reg: d, .. }) if d == reg);
        if !writes_reg {
            return None;
        }
        if let Some(sdwa) = v.sdwa {
            return (sdwa.dst_unused == 2 && matches!(sdwa.dst_sel, 4 | 5))
                .then_some(sdwa.dst_sel == 5);
        }
        if matches!(name, "v_cvt_f16_f32" | "v_interp_p2_f16") {
            return Some(v.opsel & 8 != 0);
        }
        if let Some(hop) = half_op(name) {
            return match hop {
                HalfOp::F16 {
                    op: F16Op::Unary(_),
                    packed: false,
                }
                | HalfOp::Rcp
                | HalfOp::Rsq
                | HalfOp::FmaLit
                | HalfOp::Ldexp
                | HalfOp::FrexpMant
                | HalfOp::FrexpExp
                | HalfOp::CvtNorm { .. } => Some(false),
                HalfOp::F16 { packed: false, .. }
                | HalfOp::Int { packed: false, .. }
                | HalfOp::CvtF16 { .. }
                | HalfOp::CvtInt { .. } => Some(v.opsel & 8 != 0),
                HalfOp::Mix { high } => Some(high),
                HalfOp::Fmac
                | HalfOp::PkFmac
                | HalfOp::F16 { packed: true, .. }
                | HalfOp::Int { packed: true, .. }
                | HalfOp::MadU32 { .. }
                | HalfOp::CvtPk { .. }
                | HalfOp::PkNorm { .. } => None,
            };
        }
        return None;
    }
    if buffer_d16_kept_reg(inst) == Some(reg) {
        return Some(matches!(
            name,
            "buffer_load_ubyte_d16_hi"
                | "buffer_load_sbyte_d16_hi"
                | "buffer_load_short_d16_hi"
                | "buffer_load_format_d16_hi_x"
        ));
    }
    if let Some(access) = lds_access(name)
        && !access.store
        && let Some(high) = access.d16_high
        && inst.writes.iter().any(|&(w, _)| w == Reg::V(reg))
    {
        return Some(high);
    }
    None
}

fn valu_plain_no_mods(v: &Valu, allow_dpp: bool) -> bool {
    v.neg == 0
        && v.abs == 0
        && !v.clamp
        && v.omod == 0
        && v.opsel == 0
        && v.sdwa.is_none()
        && (allow_dpp || v.dpp.is_none())
}

pub(super) fn is_plain_mov_no_mods(inst: &Inst) -> bool {
    inst.name() == "v_mov_b32"
        && !super::valu_unsupported_modifier(inst)
        && matches!(&inst.fields, Fields::Valu(v) if valu_plain_no_mods(v, true))
}

pub(super) fn valu_no_mods_no_dpp(v: &Valu) -> bool {
    v.sdwa.is_none()
        && v.dpp.is_none()
        && v.abs == 0
        && v.neg == 0
        && v.opsel == 0
        && v.opsel_hi == 0
        && v.neg_hi == 0
        && !v.clamp
        && v.omod == 0
}

pub(super) fn static_const_u32(
    inst: &Inst,
    op: &Operand,
    const_u32: &HashMap<Value, u32>,
    allow_vgpr_const: bool,
) -> Option<u32> {
    super::inline_bits(op).or_else(|| match *op {
        Operand::Scalar { code, .. } if code == crate::gfx10::NULL => Some(0),
        Operand::Scalar { code, dwords: 1 }
            if !super::is_exec_reg(Reg::S(code))
                && !super::is_vcc_reg(Reg::S(code))
                && code != crate::ir::M0 =>
        {
            inst.read(Reg::S(code))
                .and_then(|v| const_u32.get(&v).copied())
        }
        Operand::Vector { reg, dwords: 1 } if allow_vgpr_const => inst
            .read(Reg::V(reg))
            .and_then(|v| const_u32.get(&v).copied()),
        _ => None,
    })
}

fn dst_bits(mask: HalfMask) -> u32 {
    let lo = if mask.contains(HalfMask::LO) {
        0x0000_FFFF
    } else {
        0
    };
    let hi = if mask.contains(HalfMask::HI) {
        0xFFFF_0000
    } else {
        0
    };
    lo | hi
}

pub(super) fn bits_to_half(bits: u32) -> HalfMask {
    HalfMask::from_lo_hi((bits & 0x0000_FFFF) != 0, (bits & 0xFFFF_0000) != 0)
}

fn sdwa_src_demand(sel: u8) -> HalfMask {
    match sel {
        0 | 1 | 4 => HalfMask::LO,
        2 | 3 | 5 => HalfMask::HI,
        _ => HalfMask::FULL,
    }
}

/// Shared pure-ISA per-half demand for `v.src[src_idx]` of a `Fields::Valu(v)`
/// instruction given downstream destination demand `dst_need`.
pub(super) fn valu_src_half_demand(
    inst: &Inst,
    v: &Valu,
    src_idx: usize,
    dst_need: HalfMask,
    const_u32: &HashMap<Value, u32>,
    allow_vgpr_const: bool,
) -> HalfMask {
    let name = inst.name();
    if let Some(sdwa) = v.sdwa
        && src_idx < 2
    {
        return sdwa_src_demand(sdwa.src_sel[src_idx]);
    }
    if let Some(spec) = compare_spec(name)
        && spec.half.is_some()
    {
        return if matches!(spec.kind, CompareKind::ClassF16) {
            if src_idx == 0 {
                HalfMask::from_high(v.opsel & 1 != 0)
            } else {
                HalfMask::FULL
            }
        } else {
            HalfMask::from_high((v.opsel >> src_idx) & 1 != 0)
        };
    }
    if name == "v_cvt_f32_f16" && src_idx == 0 {
        return HalfMask::from_high(v.opsel & 1 != 0);
    }
    if name == "v_pack_b32_f16" && src_idx < 2 {
        return HalfMask::from_high((v.opsel >> src_idx) & 1 != 0);
    }
    if name == "v_fma_mix_f32" && src_idx < 3 {
        return if (v.opsel_hi >> src_idx) & 1 != 0 {
            HalfMask::from_high((v.opsel >> src_idx) & 1 != 0)
        } else {
            HalfMask::FULL
        };
    }
    if let Some(hop) = half_op(name) {
        match hop {
            HalfOp::F16 { packed, .. } | HalfOp::Int { packed, .. } => {
                return if packed {
                    HalfMask::from_high((v.opsel >> src_idx) & 1 != 0)
                        .union(HalfMask::from_high((v.opsel_hi >> src_idx) & 1 != 0))
                } else {
                    HalfMask::from_high((v.opsel >> src_idx) & 1 != 0)
                };
            }
            HalfOp::Fmac
            | HalfOp::FmaLit
            | HalfOp::Ldexp
            | HalfOp::FrexpMant
            | HalfOp::FrexpExp
            | HalfOp::CvtNorm { .. }
            | HalfOp::Rcp
            | HalfOp::Rsq => return HalfMask::LO,
            HalfOp::PkFmac => return HalfMask::FULL,
            HalfOp::Mix { .. } if src_idx < 3 => {
                return if (v.opsel_hi >> src_idx) & 1 != 0 {
                    HalfMask::from_high((v.opsel >> src_idx) & 1 != 0)
                } else {
                    HalfMask::FULL
                };
            }
            HalfOp::MadU32 { .. } => {
                return if src_idx < 2 {
                    HalfMask::from_high((v.opsel >> src_idx) & 1 != 0)
                } else {
                    HalfMask::FULL
                };
            }
            HalfOp::CvtPk { .. } => return HalfMask::FULL,
            HalfOp::PkNorm { f16, .. } => {
                return if f16 {
                    HalfMask::from_high((v.opsel >> src_idx) & 1 != 0)
                } else {
                    HalfMask::FULL
                };
            }
            HalfOp::CvtF16 { .. } | HalfOp::CvtInt { .. } if src_idx == 0 => {
                return HalfMask::from_high(v.opsel & 1 != 0);
            }
            _ => {}
        }
    }
    if valu_no_mods_no_dpp(v) {
        let db = dst_bits(dst_need);
        let const_src = |idx: usize| {
            v.src
                .get(idx)
                .and_then(|op| static_const_u32(inst, op, const_u32, allow_vgpr_const))
        };
        let dead_or_full = || {
            if dst_need.is_empty() {
                HalfMask::NONE
            } else {
                HalfMask::FULL
            }
        };
        match name {
            "v_and_b32" if src_idx < 2 && v.src.len() >= 2 => {
                return if let Some(m) = const_src(1 - src_idx) {
                    bits_to_half(m & db)
                } else {
                    dst_need
                };
            }
            "v_or_b32" if src_idx < 2 && v.src.len() >= 2 => {
                return if let Some(m) = const_src(1 - src_idx) {
                    bits_to_half((!m) & db)
                } else {
                    dst_need
                };
            }
            "v_xor_b32" if src_idx < 2 => return dst_need,
            "v_not_b32" if src_idx == 0 => return dst_need,
            "v_lshrrev_b32" if src_idx < 2 && v.src.len() >= 2 => {
                return if src_idx == 1 {
                    if let Some(c) = const_src(0) {
                        bits_to_half(db << (c & 31))
                    } else {
                        dead_or_full()
                    }
                } else {
                    dead_or_full()
                };
            }
            "v_ashrrev_i32" if src_idx < 2 && v.src.len() >= 2 => {
                return if src_idx == 1 {
                    if let Some(c) = const_src(0) {
                        let s = c & 31;
                        let mut used = 0u32;
                        for j in 0..32u32 {
                            if (db >> j) & 1 != 0 {
                                used |= 1u32 << (j + s).min(31);
                            }
                        }
                        bits_to_half(used)
                    } else {
                        dead_or_full()
                    }
                } else {
                    dead_or_full()
                };
            }
            "v_lshlrev_b32" if src_idx < 2 && v.src.len() >= 2 => {
                return if src_idx == 1 {
                    if let Some(c) = const_src(0) {
                        bits_to_half(db >> (c & 31))
                    } else {
                        dead_or_full()
                    }
                } else {
                    dead_or_full()
                };
            }
            "v_bfe_u32" if src_idx < 3 && v.src.len() >= 3 => {
                return if src_idx == 0 {
                    if let (Some(c_off), Some(c_wid)) = (const_src(1), const_src(2)) {
                        let off = c_off & 31;
                        let wid = c_wid & 31;
                        if wid == 0 {
                            HalfMask::NONE
                        } else {
                            let field = ((1u32 << wid) - 1) & db;
                            bits_to_half(field.checked_shl(off).unwrap_or(0))
                        }
                    } else {
                        dead_or_full()
                    }
                } else {
                    dead_or_full()
                };
            }
            "v_bfe_i32" if src_idx < 3 && v.src.len() >= 3 => {
                return if src_idx == 0 {
                    if let (Some(c_off), Some(c_wid)) = (const_src(1), const_src(2)) {
                        let off = c_off & 31;
                        let wid = c_wid & 31;
                        if wid == 0 {
                            HalfMask::NONE
                        } else {
                            let end = (off + wid).min(32);
                            let mut used = 0u32;
                            for j in 0..32u32 {
                                if (db >> j) & 1 != 0 {
                                    used |= 1u32 << (off + j).min(end - 1);
                                }
                            }
                            bits_to_half(used)
                        }
                    } else {
                        dead_or_full()
                    }
                } else {
                    dead_or_full()
                };
            }
            "v_perm_b32" if src_idx < 3 && v.src.len() >= 3 => {
                return if src_idx < 2 {
                    if let Some(sel) = const_src(2) {
                        let mut out = HalfMask::NONE;
                        for b in 0..4u32 {
                            if (db >> (8 * b)) & 0xFF == 0 {
                                continue;
                            }
                            let sb = (sel >> (8 * b)) & 0xFF;
                            let byte_need = match (src_idx, sb) {
                                (1, 0 | 1 | 8) | (0, 4 | 5 | 10) => HalfMask::LO,
                                (1, 2 | 3 | 9) | (0, 6 | 7 | 11) => HalfMask::HI,
                                _ => HalfMask::NONE,
                            };
                            out = out.union(byte_need);
                        }
                        out
                    } else {
                        dead_or_full()
                    }
                } else {
                    dead_or_full()
                };
            }
            "v_alignbit_b32" | "v_alignbyte_b32" if src_idx < 3 && v.src.len() >= 3 => {
                return if src_idx < 2 {
                    if let Some(c_s) = const_src(2) {
                        let s = if name == "v_alignbyte_b32" {
                            (c_s & 3) * 8
                        } else {
                            c_s & 31
                        };
                        let u64_used = u64::from(db) << s;
                        let bits = if src_idx == 1 {
                            u64_used as u32
                        } else {
                            (u64_used >> 32) as u32
                        };
                        bits_to_half(bits)
                    } else {
                        dead_or_full()
                    }
                } else {
                    dead_or_full()
                };
            }
            "v_bfi_b32" if src_idx < 3 && v.src.len() >= 3 => {
                return if src_idx == 1 {
                    if let Some(m) = const_src(0) {
                        bits_to_half(m & db)
                    } else {
                        dst_need
                    }
                } else if src_idx == 2 {
                    if let Some(m) = const_src(0) {
                        bits_to_half((!m) & db)
                    } else {
                        dst_need
                    }
                } else {
                    dst_need
                };
            }
            "v_and_or_b32" if src_idx < 3 && v.src.len() >= 3 => {
                return if src_idx < 2 {
                    if let Some(m) = const_src(1 - src_idx) {
                        bits_to_half(m & db)
                    } else {
                        dst_need
                    }
                } else {
                    dst_need
                };
            }
            "v_lshl_or_b32" if src_idx < 3 && v.src.len() >= 3 => {
                return if src_idx == 0 {
                    if let Some(c) = const_src(1) {
                        bits_to_half(db >> (c & 31))
                    } else {
                        dead_or_full()
                    }
                } else if src_idx == 1 {
                    dead_or_full()
                } else {
                    dst_need
                };
            }
            "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" if src_idx == 0 => {
                return HalfMask::LO;
            }
            "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" if src_idx == 0 => {
                return HalfMask::HI;
            }
            _ => {}
        }
    }
    HalfMask::FULL
}

fn image_a16_is_lo_only_dword(inst: &Inst, flat_idx: usize) -> bool {
    let Some(mimg_op) = parse_mimg(inst.name()) else {
        return false;
    };
    let Fields::Image { dim, a16, .. } = &inst.fields else {
        return false;
    };
    let shape = if u32::from(*dim) == super::IMAGE_DIM_CUBE {
        if !mimg_op.allows_cube() {
            return false;
        }
        ImageShape::Cube
    } else if let Some(shape) = ImageShape::from_mimg_dim(*dim) {
        shape
    } else {
        return false;
    };
    match mimg_op {
        MimgOp::Sample(mods) | MimgOp::Gather4(mods) => {
            if !*a16 && !mods.g16 {
                return false;
            }
            let whole =
                usize::from(mods.offset) + usize::from(mods.bias) + usize::from(mods.compare);
            let mimg_grads = if mods.grad {
                shape.mimg_grad_components()
            } else {
                0
            };
            let grad_dwords_per_axis = usize::from(if mods.g16 {
                mimg_grads.div_ceil(2)
            } else {
                mimg_grads
            });
            if mods.g16 && mimg_grads % 2 == 1 {
                let ddx_last = whole + grad_dwords_per_axis - 1;
                let ddy_last = whole + 2 * grad_dwords_per_axis - 1;
                if flat_idx == ddx_last || flat_idx == ddy_last {
                    return true;
                }
            }
            if !*a16 {
                return false;
            }
            let packed_count = shape.mimg_coords() + u8::from(mods.lod || mods.clamp);
            let coord_start = whole + 2 * grad_dwords_per_axis;
            let packed_dwords = usize::from(packed_count.div_ceil(2));
            packed_count % 2 == 1 && flat_idx == coord_start + packed_dwords - 1
        }
        MimgOp::Load { mip } | MimgOp::Store { mip } => {
            if !*a16 {
                return false;
            }
            let total = shape.components() + u8::from(mip);
            total % 2 == 1 && flat_idx == usize::from(total.div_ceil(2)) - 1
        }
        MimgOp::Atomic(_) => {
            if !*a16 {
                return false;
            }
            let total = shape.components();
            total % 2 == 1 && flat_idx == usize::from(total.div_ceil(2)) - 1
        }
        MimgOp::GetResinfo => *a16 && flat_idx == 0,
        MimgOp::GetLod => {
            if !*a16 {
                return false;
            }
            let total = shape.mimg_coords();
            total % 2 == 1 && flat_idx == usize::from(total.div_ceil(2)) - 1
        }
    }
}

fn is_relative_dst_write(name: &str) -> bool {
    matches!(
        name,
        "v_movreld_b32" | "v_movrelsd_b32" | "v_movrelsd_2_b32" | "v_swaprel_b32"
    )
}

fn exec_all_active(
    program: &Program,
    inst: &Inst,
    uses_exec: bool,
    all_active: &HashSet<Value>,
    hi_all_active: &HashSet<Value>,
) -> bool {
    super::exec::exec_is_all_active(program, inst, uses_exec, all_active, hi_all_active)
}

/// Precomputed backward per-half liveness for VGPR SSA values.
#[derive(Clone, Debug, Default)]
pub(super) struct HalfLive {
    needed: HashMap<Value, HalfMask>,
    all_active: HashSet<Value>,
    hi_all_active: HashSet<Value>,
    uses_exec: bool,
    wave64: bool,
}

fn add_needed(needed: &mut HashMap<Value, HalfMask>, val: Value, mask: HalfMask) -> bool {
    if mask.is_empty() {
        return false;
    }
    let entry = needed.entry(val).or_insert(HalfMask::NONE);
    let next = entry.union(mask);
    if next != *entry {
        *entry = next;
        true
    } else {
        false
    }
}

fn add_reg_role(
    inst: &Inst,
    op_reads: &[Reg],
    needed: &mut HashMap<Value, HalfMask>,
    reg: u8,
    dwords: u8,
    first_need: HalfMask,
) -> bool {
    let mut changed = false;
    for k in 0..dwords {
        let Some(rk) = reg.checked_add(k) else {
            continue;
        };
        let r = Reg::V(rk);
        if op_reads.contains(&r)
            && let Some(sv) = inst.read(r)
        {
            let need = if k == 0 { first_need } else { HalfMask::FULL };
            changed |= add_needed(needed, sv, need);
        }
    }
    changed
}

impl HalfLive {
    pub(super) fn build(
        program: &Program,
        uses_exec: bool,
        all_active: &HashSet<Value>,
        hi_all_active: &HashSet<Value>,
    ) -> Self {
        let op_reads: Vec<Vec<Vec<Reg>>> = program
            .blocks
            .iter()
            .map(|b| {
                b.insts
                    .iter()
                    .map(|inst| crate::ir::operand_reads(program, inst))
                    .collect()
            })
            .collect();

        let const_u32 = super::exec::collect_const_u32(program, uses_exec);
        let mut needed: HashMap<Value, HalfMask> = HashMap::new();

        loop {
            let mut changed = false;
            for (bi, block) in program.blocks.iter().enumerate().rev() {
                for (ii, inst) in block.insts.iter().enumerate().rev() {
                    let name = inst.name();
                    let exec_all =
                        exec_all_active(program, inst, uses_exec, all_active, hi_all_active);
                    let has_dpp = dpp_of(inst).is_some();

                    // 1. Explicit operand reads.
                    if let Fields::Valu(v) = &inst.fields
                        && !has_dpp
                        && !matches!(
                            name,
                            "v_movrels_b32"
                                | "v_movreld_b32"
                                | "v_movrelsd_b32"
                                | "v_movrelsd_2_b32"
                                | "v_swaprel_b32"
                                | "v_swap_b32"
                        )
                    {
                        if matches!(name, "v_mov_b32" | "v_cndmask_b32")
                            && valu_plain_no_mods(v, false)
                        {
                            let dst_need = inst
                                .writes
                                .iter()
                                .find(|&&(r, _)| matches!(r, Reg::V(_)))
                                .and_then(|&(_, dv)| needed.get(&dv).copied())
                                .unwrap_or(HalfMask::NONE);
                            let n_data = if name == "v_mov_b32" { 1 } else { 2 };
                            for (si, op) in v.src.iter().enumerate() {
                                if let Operand::Vector { reg, dwords } = *op {
                                    let need = if si < n_data && dwords == 1 {
                                        dst_need
                                    } else {
                                        HalfMask::FULL
                                    };
                                    for k in 0..dwords {
                                        if let Some(rk) = reg.checked_add(k)
                                            && let Some(sv) = inst.read(Reg::V(rk))
                                        {
                                            changed |= add_needed(&mut needed, sv, need);
                                        }
                                    }
                                }
                            }
                        } else if matches!(
                            name,
                            "v_interp_p1ll_f16" | "v_interp_p1lv_f16" | "v_interp_p2_f16"
                        ) {
                            for (si, op) in v.src.iter().enumerate() {
                                if let Operand::Vector { reg, dwords } = *op {
                                    let need =
                                        if name == "v_interp_p1lv_f16" && si == 2 && dwords == 1 {
                                            let word_hi = v.src.first().is_some_and(|a| {
                                            matches!(*a, Operand::Attr { high, .. } if high)
                                        });
                                            HalfMask::from_high(word_hi)
                                        } else {
                                            HalfMask::FULL
                                        };
                                    for k in 0..dwords {
                                        if let Some(rk) = reg.checked_add(k)
                                            && let Some(sv) = inst.read(Reg::V(rk))
                                        {
                                            changed |= add_needed(&mut needed, sv, need);
                                        }
                                    }
                                }
                            }
                        } else {
                            let dst_need = inst
                                .writes
                                .iter()
                                .find(|&&(r, _)| matches!(r, Reg::V(_)))
                                .map(|&(_, dv)| needed.get(&dv).copied().unwrap_or(HalfMask::NONE))
                                .unwrap_or(HalfMask::FULL);
                            for (si, op) in v.src.iter().enumerate() {
                                if let Operand::Vector { reg, dwords } = *op {
                                    let need = if dwords == 1 {
                                        valu_src_half_demand(
                                            inst, v, si, dst_need, &const_u32, !uses_exec,
                                        )
                                    } else {
                                        HalfMask::FULL
                                    };
                                    for k in 0..dwords {
                                        if let Some(rk) = reg.checked_add(k)
                                            && let Some(sv) = inst.read(Reg::V(rk))
                                        {
                                            changed |= add_needed(&mut needed, sv, need);
                                        }
                                    }
                                }
                            }
                        }
                    } else if let Fields::Valu(v) = &inst.fields
                        && has_dpp
                        && name == "v_mov_b32"
                        && valu_plain_no_mods(v, true)
                        && !super::valu_unsupported_modifier(inst)
                    {
                        let dst_need = inst
                            .writes
                            .iter()
                            .find(|&&(r, _)| matches!(r, Reg::V(_)))
                            .and_then(|&(_, dv)| needed.get(&dv).copied())
                            .unwrap_or(HalfMask::NONE);
                        for op in &v.src {
                            if let Operand::Vector { reg, dwords } = *op {
                                let need = if dwords == 1 {
                                    dst_need
                                } else {
                                    HalfMask::FULL
                                };
                                for k in 0..dwords {
                                    if let Some(rk) = reg.checked_add(k)
                                        && let Some(sv) = inst.read(Reg::V(rk))
                                    {
                                        changed |= add_needed(&mut needed, sv, need);
                                    }
                                }
                            }
                        }
                    } else if let Fields::Image { data, addr, .. } = &inst.fields {
                        let mut flat_idx = 0usize;
                        for op in addr {
                            if let Operand::Vector { reg, dwords } = *op {
                                for k in 0..dwords {
                                    if let Some(rk) = reg.checked_add(k) {
                                        let r = Reg::V(rk);
                                        if op_reads[bi][ii].contains(&r)
                                            && let Some(sv) = inst.read(r)
                                        {
                                            let need = if image_a16_is_lo_only_dword(inst, flat_idx)
                                            {
                                                HalfMask::LO
                                            } else {
                                                HalfMask::FULL
                                            };
                                            changed |= add_needed(&mut needed, sv, need);
                                        }
                                    }
                                    flat_idx += 1;
                                }
                            }
                        }
                        if let Operand::Vector { reg, dwords } = *data {
                            changed |= add_reg_role(
                                inst,
                                &op_reads[bi][ii],
                                &mut needed,
                                reg,
                                dwords,
                                HalfMask::FULL,
                            );
                        }
                    } else if let Some(m_op) = mubuf_op(inst)
                        && matches!(
                            m_op,
                            super::memory_helpers::MubufOp::StoreSubword { .. }
                                | super::memory_helpers::MubufOp::StoreSubwordD16 { .. }
                        )
                    {
                        let d16_hi =
                            matches!(m_op, super::memory_helpers::MubufOp::StoreSubwordD16 { .. });
                        if let Fields::Buffer { data, addr, .. } = &inst.fields {
                            if let Operand::Vector { reg, dwords } = *addr {
                                changed |= add_reg_role(
                                    inst,
                                    &op_reads[bi][ii],
                                    &mut needed,
                                    reg,
                                    dwords,
                                    HalfMask::FULL,
                                );
                            }
                            if let Some(Operand::Vector { reg, dwords }) = *data {
                                changed |= add_reg_role(
                                    inst,
                                    &op_reads[bi][ii],
                                    &mut needed,
                                    reg,
                                    dwords,
                                    HalfMask::from_high(d16_hi),
                                );
                            }
                        }
                    } else if let Some(access) = lds_access(name)
                        && access.store
                        && matches!(access.kind, LdsKind::Subword(_))
                    {
                        if let Fields::Ds { addr, data, .. } = &inst.fields {
                            if let Some(Operand::Vector { reg, dwords }) = *addr {
                                changed |= add_reg_role(
                                    inst,
                                    &op_reads[bi][ii],
                                    &mut needed,
                                    reg,
                                    dwords,
                                    HalfMask::FULL,
                                );
                            }
                            for (di, op) in data.iter().enumerate() {
                                if let Operand::Vector { reg, dwords } = *op {
                                    let need = if di == 0 {
                                        HalfMask::from_high(access.d16_high == Some(true))
                                    } else {
                                        HalfMask::FULL
                                    };
                                    changed |= add_reg_role(
                                        inst,
                                        &op_reads[bi][ii],
                                        &mut needed,
                                        reg,
                                        dwords,
                                        need,
                                    );
                                }
                            }
                        }
                    } else if let Fields::Exp {
                        src, compr: true, ..
                    } = &inst.fields
                    {
                        for (i, op_opt) in src.iter().enumerate() {
                            if let Some(Operand::Vector { reg, dwords }) = *op_opt {
                                let need = HalfMask::from_high(i % 2 == 1);
                                changed |= add_reg_role(
                                    inst,
                                    &op_reads[bi][ii],
                                    &mut needed,
                                    reg,
                                    dwords,
                                    need,
                                );
                            }
                        }
                    } else {
                        for &(reg, val) in &inst.reads {
                            if matches!(reg, Reg::V(_)) && op_reads[bi][ii].contains(&reg) {
                                changed |= add_needed(&mut needed, val, HalfMask::FULL);
                            }
                        }
                    }

                    // 2. Implicit old-destination reads on VGPR writes.
                    for &(reg, dst_val) in &inst.writes {
                        let Reg::V(r) = reg else { continue };
                        let Some(old) = inst.read(reg) else {
                            continue;
                        };
                        let dst_need = needed.get(&dst_val).copied().unwrap_or(HalfMask::NONE);
                        let old_need = if let Some(written_high) = partial_write_half(inst, r) {
                            if exec_all && !has_dpp {
                                dst_need.intersect(HalfMask::from_high(!written_high))
                            } else {
                                dst_need
                            }
                        } else if !reads_old_destination_reg(inst, r)
                            && !is_relative_dst_write(name)
                        {
                            if exec_all && !has_dpp {
                                HalfMask::NONE
                            } else {
                                dst_need
                            }
                        } else if name == "v_fmac_f16" {
                            dst_need.union(HalfMask::LO)
                        } else if matches!(
                            name,
                            "v_fmac_f32"
                                | "v_fmac_legacy_f32"
                                | "v_mac_f32"
                                | "v_pk_fmac_f16"
                                | "v_dot2c_f32_f16"
                                | "v_dot4c_i32_i8"
                        ) {
                            HalfMask::FULL
                        } else {
                            dst_need
                        };
                        changed |= add_needed(&mut needed, old, old_need);
                    }
                }

                for phi in &block.phis {
                    if !matches!(phi.reg, Reg::V(_)) {
                        continue;
                    }
                    let dst_need = needed.get(&phi.value).copied().unwrap_or(HalfMask::NONE);
                    if dst_need.is_empty() {
                        continue;
                    }
                    for &arg in &phi.args {
                        if arg != phi.value {
                            changed |= add_needed(&mut needed, arg, dst_need);
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        Self {
            needed,
            all_active: all_active.clone(),
            hi_all_active: hi_all_active.clone(),
            uses_exec,
            wave64: program.wave64,
        }
    }

    pub(super) fn needed(&self, value: Value) -> HalfMask {
        self.needed.get(&value).copied().unwrap_or(HalfMask::NONE)
    }

    /// Whether `inst`'s partial write to `dst_value` (writing `written_high`)
    /// executes under all-active `EXEC` with no DPP and its untouched half
    /// `!written_high` is provably dead.
    pub(super) fn kept_half_dead(&self, inst: &Inst, dst_value: Value, written_high: bool) -> bool {
        let lo_ok = !self.uses_exec
            || inst
                .read(Reg::S(crate::ir::EXEC))
                .is_some_and(|v| self.all_active.contains(&v));
        let hi_ok = !self.uses_exec
            || !self.wave64
            || inst
                .read(Reg::S(crate::ir::EXEC + 1))
                .is_some_and(|v| self.hi_all_active.contains(&v));
        lo_ok
            && hi_ok
            && dpp_of(inst).is_none()
            && !self
                .needed(dst_value)
                .contains(HalfMask::from_high(!written_high))
    }

    /// Whether `inst` is a non-accumulator partial-half write to `Reg::V(reg)`
    /// (`dst_value`) under all-active `EXEC` (no DPP) whose kept half is
    /// provably dead.
    pub(super) fn kept_half_dead_write(&self, inst: &Inst, reg: u8, dst_value: Value) -> bool {
        partial_write_half(inst, reg)
            .is_some_and(|written_high| self.kept_half_dead(inst, dst_value, written_high))
    }
}
