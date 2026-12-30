//! 32-bit scalar ALU helpers (`s_pack_*`, `s_sext_*`, `s_absdiff_i32`,
//! `s_bcnt0_i32_b32`, `s_ff0_i32_b32`, `s_quadmask_b32`, and SWAR bit helpers
//! shared with 64-bit scalar ops) plus `NULL` destination detection.
//!
//! AMD RDNA 2 ISA Reference Guide sections 12.1 and 12.2.

use super::*;

const GLSL_SABS: u32 = 5;
const GLSL_FIND_I_LSB: u32 = 73;

/// `s_pack_ll_b32_b16`, `s_pack_lh_b32_b16`, and `s_pack_hh_b32_b16`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::spirv) enum PackB16 {
    Ll,
    Lh,
    Hh,
}

/// Whether `inst` writes to the architectural `NULL` register (code 125),
/// whose written value is discarded while live `SCC` updates still run.
pub(in crate::spirv) fn is_null_dst(inst: &Inst) -> bool {
    matches!(
        &inst.fields,
        Fields::Sop {
            dst: Some(Operand::Scalar {
                code: crate::gfx10::NULL,
                ..
            }),
            ..
        } | Fields::Valu(crate::gfx10::Valu {
            dst: Some(Operand::Scalar {
                code: crate::gfx10::NULL,
                ..
            }),
            ..
        })
    )
}

impl StageEmit<'_> {
    pub(super) fn emit_pack_b16(
        &self,
        writer: &mut Writer,
        kind: PackB16,
        s0: u32,
        s1: u32,
        op_target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let mask_lo = || self.constant(Ty::U32, 0xFFFF, offset);
        let mask_hi = || self.constant(Ty::U32, 0xFFFF_0000, offset);
        let c16 = || self.constant(Ty::U32, 16, offset);
        let (lo, hi) = match kind {
            PackB16::Ll => {
                let lo = self.binary(writer, OP_BITWISE_AND, s0, mask_lo()?);
                let hi = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, s1, c16()?);
                (lo, hi)
            }
            PackB16::Lh => {
                let lo = self.binary(writer, OP_BITWISE_AND, s0, mask_lo()?);
                let hi = self.binary(writer, OP_BITWISE_AND, s1, mask_hi()?);
                (lo, hi)
            }
            PackB16::Hh => {
                let lo = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, s0, c16()?);
                let hi = self.binary(writer, OP_BITWISE_AND, s1, mask_hi()?);
                (lo, hi)
            }
        };
        writer.op(OP_BITWISE_OR, &[self.u32_type, op_target, lo, hi]);
        Ok(())
    }

    pub(super) fn emit_sext(
        &self,
        writer: &mut Writer,
        shift: u32,
        src: u32,
        op_target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let c = self.constant(Ty::U32, shift, offset)?;
        let up = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, src, c);
        writer.op(
            OP_SHIFT_RIGHT_ARITHMETIC,
            &[self.u32_type, op_target, up, c],
        );
        Ok(())
    }

    /// `s_absdiff_i32` (SOP2 0x02c, AMD RDNA 2 section 12.1):
    /// `temp = S0.i - S1.i; D.i = (temp < 0) ? -temp : temp; SCC = (D.i != 0)`.
    pub(super) fn emit_absdiff_i32(&self, writer: &mut Writer, s0: u32, s1: u32, op_target: u32) {
        let diff = self.binary(writer, OP_I_SUB, s0, s1);
        writer.op(
            OP_EXT_INST,
            &[self.u32_type, op_target, self.glsl, GLSL_SABS, diff],
        );
    }

    pub(super) fn emit_bcnt0_b32(&self, writer: &mut Writer, src: u32, op_target: u32) {
        let inv = writer.id();
        writer.op(OP_NOT, &[self.u32_type, inv, src]);
        writer.op(OP_BIT_COUNT, &[self.u32_type, op_target, inv]);
    }

    pub(super) fn emit_ff0_b32(&self, writer: &mut Writer, src: u32, op_target: u32) {
        let inv = writer.id();
        writer.op(OP_NOT, &[self.u32_type, inv, src]);
        writer.op(
            OP_EXT_INST,
            &[self.u32_type, op_target, self.glsl, GLSL_FIND_I_LSB, inv],
        );
    }

    /// Collapse each 4-bit nibble of `src` into 1 bit at positions `0..8`
    /// (`out[i] = (src[4*i+3 : 4*i] != 0)`), with bits `8..32` zeroed.
    pub(in crate::spirv::emit_stage) fn emit_quadmask_u32(
        &self,
        writer: &mut Writer,
        src: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let c = |n: u32| self.constant(Ty::U32, n, offset);
        let s1 = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, src, self.one);
        let t1 = self.binary(writer, OP_BITWISE_OR, src, s1);
        let s2 = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, t1, c(2)?);
        let t2 = self.binary(writer, OP_BITWISE_OR, t1, s2);
        let m1 = self.binary(writer, OP_BITWISE_AND, t2, c(0x1111_1111)?);
        let s3 = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, m1, c(3)?);
        let t3 = self.binary(writer, OP_BITWISE_OR, m1, s3);
        let m2 = self.binary(writer, OP_BITWISE_AND, t3, c(0x0303_0303)?);
        let s6 = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, m2, c(6)?);
        let t4 = self.binary(writer, OP_BITWISE_OR, m2, s6);
        let m3 = self.binary(writer, OP_BITWISE_AND, t4, c(0x000F_000F)?);
        let s12 = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, m3, c(12)?);
        let t5 = self.binary(writer, OP_BITWISE_OR, m3, s12);
        Ok(self.binary(writer, OP_BITWISE_AND, t5, c(0xFF)?))
    }

    /// Replicate each of the low 16 bits of `src16` (upper 16 bits must be 0)
    /// into adjacent pairs `out[2*i] = out[2*i+1] = src16[i]`.
    pub(in crate::spirv::emit_stage) fn emit_bitreplicate_16_to_32(
        &self,
        writer: &mut Writer,
        src16: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let c = |n: u32| self.constant(Ty::U32, n, offset);
        let mut x = src16;
        for (shift, mask) in [
            (8, 0x00FF_00FF),
            (4, 0x0F0F_0F0F),
            (2, 0x3333_3333),
            (1, 0x5555_5555),
        ] {
            let sh = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, x, c(shift)?);
            let or = self.binary(writer, OP_BITWISE_OR, x, sh);
            x = self.binary(writer, OP_BITWISE_AND, or, c(mask)?);
        }
        let sh1 = self.binary(writer, OP_SHIFT_LEFT_LOGICAL, x, self.one);
        Ok(self.binary(writer, OP_BITWISE_OR, x, sh1))
    }
}
