//! Static quad-local `v_permlane16_b32` and `ds_swizzle_b32` classification.

use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Reg, Value};
use std::collections::HashMap;

/// Static quad-local `v_permlane16_b32` selector classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::spirv) struct PermlaneQuadLocal {
    pub(in crate::spirv) s1: u32,
    pub(in crate::spirv) s2: u32,
    pub(in crate::spirv) quad_uniform: bool,
}

impl PermlaneQuadLocal {
    /// Within-quad source lane index `0..4` for `place` in `0..16`.
    pub(in crate::spirv) fn lane_in_quad(self, place: u32) -> u32 {
        let word = if place < 8 { self.s1 } else { self.s2 };
        ((word >> (4 * (place & 7))) & 0xF) & 3
    }

    /// Whether `OpGroupNonUniformQuadBroadcast` lowering needs
    /// `SubgroupLocalInvocationId` (false when every lane reads the same
    /// within-quad lane).
    pub(in crate::spirv) fn needs_lane(self) -> bool {
        if !self.quad_uniform {
            return true;
        }
        let q0 = self.lane_in_quad(0);
        (1..4).any(|p| self.lane_in_quad(p) != q0)
    }
}

fn static_permlane_selector(
    inst: &Inst,
    op: Operand,
    const_u32: &HashMap<Value, u32>,
) -> Option<u32> {
    match op {
        Operand::Scalar { code, .. } if code == crate::gfx10::NULL => Some(0),
        Operand::Scalar { code, dwords: 1 } => inst
            .read(Reg::S(code))
            .and_then(|v| const_u32.get(&v).copied()),
        _ => super::super::inline_bits(&op),
    }
}

/// Classify `v_permlane16_b32` with static `u32` selectors whose lanes never
/// cross a 4-lane quad boundary: `forall i in 0..16, (nib(i) >> 2) == (i >> 2)`.
/// `v_permlanex16_b32` always swaps across 16-lane rows and returns `None`.
pub(in crate::spirv) fn permlane_quad_local(
    inst: &Inst,
    const_u32: &HashMap<Value, u32>,
) -> Option<PermlaneQuadLocal> {
    if inst.name() != "v_permlane16_b32" {
        return None;
    }
    let Fields::Valu(v) = &inst.fields else {
        return None;
    };
    if v.src.len() != 3 {
        return None;
    }
    let s1 = static_permlane_selector(inst, v.src[1], const_u32)?;
    let s2 = static_permlane_selector(inst, v.src[2], const_u32)?;
    let nib = |i: u32| -> u32 {
        let word = if i < 8 { s1 } else { s2 };
        (word >> (4 * (i & 7))) & 0xF
    };
    if !(0..16).all(|i| (nib(i) >> 2) == (i >> 2)) {
        return None;
    }
    let quad_uniform = (0..16).all(|i| (nib(i) & 3) == (nib(i & 3) & 3));
    Some(PermlaneQuadLocal {
        s1,
        s2,
        quad_uniform,
    })
}

/// If `inst` is `ds_swizzle_b32` in valid quad mode (`(offset16 & 0xFF00) == 0x8000`),
/// returns the 8-bit quad permutation control word.
pub(in crate::spirv) fn ds_swizzle_quad_perm(inst: &Inst) -> Option<u32> {
    if inst.name() != "ds_swizzle_b32" {
        return None;
    }
    let Fields::Ds {
        offset0, offset1, ..
    } = &inst.fields
    else {
        return None;
    };
    let offset16 = (u32::from(*offset1) << 8) | u32::from(*offset0);
    ((offset16 & 0xFF00) == 0x8000).then_some(offset16 & 0xFF)
}
