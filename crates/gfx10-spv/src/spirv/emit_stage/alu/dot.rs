//! The dot products of packed signed bytes, `v_dot4_i32_i8` (VOP3P 0x16) and
//! `v_dot4c_i32_i8` (VOP2 0x0d).
//!
//! AMD RDNA2 ISA reference guide, sections 12.10 and 12.7:
//! `D.i32 = S0.i8[0] * S1.i8[0] + .. + S0.i8[3] * S1.i8[3] + S2.i32`, with
//! `v_dot4c` adding `D.i32` instead. The sum wraps; `clamp` saturates it
//! (section 6.5, and LLVM's pattern of `v_dot4_i32_i8` with `clamp` as a
//! signed saturating add of the products to `src2`). Both are `OpSDot` of two
//! 4x8 packed words, core in SPIR-V 1.6 and behind `shaderIntegerDotProduct`,
//! which Vulkan 1.3 requires.
//!
//! Operand selects: table 86 of the guide defines them for the VOP3P format,
//! whose sources it calls pairs of 16-bit inputs: `op_sel` picks the half of
//! the register that is a source's low input (bytes 0 and 1) and `op_sel_hi`
//! the half that is its high input (bytes 2 and 3). The instruction's own entry
//! says nothing about them, and LLVM's definition has no `op_sel` operand for
//! it, so this reading rests on the format table alone. The identity is public
//! for the instruction itself: LLVM's assembler test
//! `llvm/test/MC/AMDGPU/gfx1011_dlops.s` encodes the plain
//! `v_dot4_i32_i8 v0, v1, v2, v3` with `op_sel` 0 and `op_sel_hi` 7.
//!
//! An inline constant source is one 32-bit value before the selects, as these
//! instructions read a source as 32 bits: an integer is sign-extended and a
//! float is its single-precision bits. The public text that says so of the
//! hardware, the comment on `getInlineEncodingV216` in LLVM's
//! `AMDGPUBaseInfo.cpp`, is about the packed 16-bit forms.

use super::*;

/// `OpSDot` and `OpSDotAccSat` (SPIR-V 1.6).
const OP_SDOT: u32 = 4450;
const OP_SDOT_ACC_SAT: u32 = 4453;
/// The packed vector format `PackedVectorFormat4x8Bit`.
const PACKED_4X8: u32 = 0;
/// `OpBitFieldInsert` and `OpBitFieldUExtract`.
const OP_BIT_FIELD_INSERT: u32 = 201;
const OP_BIT_FIELD_U_EXTRACT: u32 = 203;
/// The unsigned constants the operand selects use.
pub(in crate::spirv) const DOT_U32S: [u32; 2] = [0, 16];

pub(in crate::spirv) fn is_dot_op(name: &str) -> bool {
    matches!(name, "v_dot4_i32_i8" | "v_dot4c_i32_i8")
}

/// Why this form of a dot product is not lowered, by name, if it is not.
pub(in crate::spirv) fn dot_refusal(inst: &Inst) -> Option<&'static str> {
    let Fields::Valu(value) = &inst.fields else {
        return Some("dot product encoding");
    };
    if value.dpp.is_some() {
        return Some("dot product with DPP");
    }
    if value.sdwa.is_some() {
        return Some("dot product with SDWA");
    }
    let packed = inst.name() == "v_dot4_i32_i8";
    let expected = if packed {
        crate::gfx10::Encoding::Vop3p
    } else {
        crate::gfx10::Encoding::Vop2
    };
    if inst.machine.encoding != expected {
        return Some("dot product encoding");
    }
    if value.neg != 0 || value.neg_hi != 0 || value.abs != 0 || value.omod != 0 {
        return Some("dot product source modifier");
    }
    if !packed {
        return None;
    }
    // `src2` is one 32-bit addend, not a pair of 16-bit inputs.
    if value.opsel & 0b100 != 0 || value.opsel_hi & 0b100 == 0 {
        return Some("dot product operand select on src2");
    }
    None
}

impl StageEmit<'_> {
    pub(in crate::spirv::emit_stage) fn alu_dot(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let unsupported = || ShaderError::Unsupported { offset, what: name };
        if let Some(what) = dot_refusal(inst) {
            return Err(ShaderError::Unsupported { offset, what });
        }
        let Fields::Valu(value) = &inst.fields else {
            return Err(unsupported());
        };
        let sources = operands(inst);
        let packed = name == "v_dot4_i32_i8";
        if sources.len() < if packed { 3 } else { 2 } {
            return Err(unsupported());
        }
        let mut factors = [0u32; 2];
        for (index, factor) in factors.iter_mut().enumerate() {
            let word = self.operand(writer, defined, sources[index], Ty::U32, inst)?;
            *factor = if packed {
                let low = value.opsel >> index & 1;
                let high = value.opsel_hi >> index & 1;
                self.dot_halves(writer, word, low, high, offset)?
            } else {
                word
            };
        }
        let addend = if packed {
            self.operand(writer, defined, sources[2], Ty::U32, inst)?
        } else {
            let Some(Operand::Vector { reg: dst, .. }) = value.dst else {
                return Err(unsupported());
            };
            let old = inst.read(Reg::V(dst)).ok_or(ShaderError::Unsupported {
                offset,
                what: "accumulator",
            })?;
            if !defined.contains(&old) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "accumulator is not defined",
                });
            }
            let slot = self.slot(old, offset)?;
            let ty = self.ty(old);
            self.coerce(writer, slot, ty, Ty::U32)
        };
        let Some(&(_, result)) = inst.writes.first() else {
            return Err(unsupported());
        };
        let dst = self.slot(result, offset)?;
        let target = if self.uses_exec { writer.id() } else { dst };
        let [a, b] = factors;
        if value.clamp {
            writer.op(
                OP_SDOT_ACC_SAT,
                &[self.u32_type, target, a, b, addend, PACKED_4X8],
            );
        } else {
            let dot = writer.id();
            writer.op(OP_SDOT, &[self.u32_type, dot, a, b, PACKED_4X8]);
            writer.op(OP_IADD, &[self.u32_type, target, dot, addend]);
        }
        self.finish_vector(writer, defined, inst, result, target, Ty::U32)
    }

    /// `word` with its low 16 bits taken from half `low` of the register and
    /// its high 16 bits from half `high`.
    fn dot_halves(
        &self,
        writer: &mut Writer,
        word: u32,
        low: u8,
        high: u8,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        if (low, high) == (0, 1) {
            return Ok(word);
        }
        let sixteen = self.constant(Ty::U32, 16, offset)?;
        let zero = self.constant(Ty::U32, 0, offset)?;
        let mut halves = [0u32; 2];
        for (half, from) in halves.iter_mut().zip([low, high]) {
            let at = if from == 0 { zero } else { sixteen };
            *half = writer.id();
            writer.op(
                OP_BIT_FIELD_U_EXTRACT,
                &[self.u32_type, *half, word, at, sixteen],
            );
        }
        let joined = writer.id();
        writer.op(
            OP_BIT_FIELD_INSERT,
            &[
                self.u32_type,
                joined,
                halves[0],
                halves[1],
                sixteen,
                sixteen,
            ],
        );
        Ok(joined)
    }
}
