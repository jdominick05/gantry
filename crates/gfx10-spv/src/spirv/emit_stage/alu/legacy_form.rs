//! How the legacy multiply (`0.0 * anything` is `+0.0`) is written under hardware FTZ.
//!
//! Where both operands are unknown, the `legacy_mul` helper uses [`hardware_body`]: it tests
//! both operands with `OpFOrdEqual` against `+0.0`, computes `OpFMul(left, right)`, and uses a
//! bitwise outer `OpSelect` to force exact `+0.0` whenever either operand is zero (covering
//! `±0.0 * ±Inf`, `±0.0 * NaN`, and `-0.0 * +1.0` without extra pre-selects). Where the
//! instruction itself says more about an operand, the multiply is written at the site with less:
//! see [`KnownOperands`].

use super::*;

/// What a legacy multiply's operand fields say for certain, without any look at values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::spirv) enum KnownOperands {
    Nothing,
    /// A constant operand is zero, or a denormal that reads as zero: the product is `+0.0`.
    Zero,
    /// The operand at this index is a finite constant that is not zero, so only the other
    /// one has to be tested.
    Factor(usize),
    /// Both operands are the same register with the same modifiers. `x * x` is already
    /// `+0.0` for a zero of either sign and NaN for a NaN.
    Square,
}

impl KnownOperands {
    /// Whether the site's multiply needs a `NoContraction` id of its own.
    pub(in crate::spirv) fn has_product(self) -> bool {
        matches!(self, Self::Factor(_) | Self::Square)
    }
}

/// Read what `inst`, a `v_mul_legacy_f32`, says about its factors.
pub(in crate::spirv) fn known_operands(inst: &Inst) -> KnownOperands {
    let Fields::Valu(valu) = &inst.fields else {
        return KnownOperands::Nothing;
    };
    // SDWA and DPP change what an operand field reads.
    if valu.sdwa.is_some() || valu.dpp.is_some() || valu.src.len() < 2 {
        return KnownOperands::Nothing;
    }
    let modifiers = |index: usize| ((valu.abs >> index) & 1, (valu.neg >> index) & 1);
    let constant = |index: usize| {
        let (abs, neg) = modifiers(index);
        let bits = inline_bits(&valu.src[index])?;
        let bits = if abs != 0 { bits & ABS_MASK } else { bits };
        Some(bits ^ (u32::from(neg) << 31))
    };
    let constants = [constant(0), constant(1)];
    if constants
        .iter()
        .flatten()
        .any(|bits| bits & ABS_MASK < MIN_NORMAL)
    {
        return KnownOperands::Zero;
    }
    if let Some(index) = constants
        .iter()
        .position(|c| c.is_some_and(|bits| f32::from_bits(bits).is_finite()))
    {
        return KnownOperands::Factor(index);
    }
    if valu.src[0] == valu.src[1] && modifiers(0) == modifiers(1) {
        return KnownOperands::Square;
    }
    KnownOperands::Nothing
}

fn value(writer: &mut Writer, opcode: u32, ty: u32, operands: &[u32]) -> u32 {
    let id = writer.id();
    let mut words = vec![ty, id];
    words.extend_from_slice(operands);
    writer.op(opcode, &words);
    id
}

/// The helper's body when nothing is known: returns the id of the result. `product` is the
/// `OpFMul` the header decorated `NoContraction`.
#[allow(clippy::too_many_arguments)]
pub(super) fn hardware_body(
    writer: &mut Writer,
    f32_type: u32,
    u32_type: u32,
    bool_type: u32,
    zero: u32,
    zero_bits: u32,
    left: u32,
    right: u32,
    product: u32,
) -> u32 {
    // The flush mode makes these true for a denormal too. The bitwise select
    // below unconditionally forces `+0.0` whenever `any_zero` is true, covering
    // `±0.0 * ±Inf`, `±0.0 * NaN`, and `-0.0 * +1.0` without extra pre-selects.
    let left_is_zero = value(writer, OP_F_ORD_EQUAL, bool_type, &[left, zero]);
    let right_is_zero = value(writer, OP_F_ORD_EQUAL, bool_type, &[right, zero]);
    let any_zero = value(
        writer,
        OP_LOGICAL_OR,
        bool_type,
        &[left_is_zero, right_is_zero],
    );
    writer.op(OP_FMUL, &[f32_type, product, left, right]);
    // Selected on the bits: a float select of `+0.0` over a product that is already a zero
    // may be dropped, and the product's zero may be negative.
    let bits = value(writer, OP_BITCAST, u32_type, &[product]);
    let chosen = value(writer, OP_SELECT, u32_type, &[any_zero, zero_bits, bits]);
    value(writer, OP_BITCAST, f32_type, &[chosen])
}

impl StageEmit<'_> {
    /// A legacy multiply at its site, for operands the instruction says something about.
    /// Returns `None` for [`KnownOperands::Nothing`] and outside hardware FTZ, where the
    /// shared helper does the work.
    pub(super) fn emit_known_legacy_mul(
        &self,
        writer: &mut Writer,
        inst: &Inst,
        site: (usize, usize),
        left: u32,
        right: u32,
        target: Option<u32>,
    ) -> Result<Option<u32>, ShaderError> {
        if !self.hw_ftz32 {
            return Ok(None);
        }
        let known = known_operands(inst);
        if known == KnownOperands::Nothing {
            return Ok(None);
        }
        let missing = || ShaderError::Unsupported {
            offset: inst.machine.offset,
            what: "legacy mul ids",
        };
        let zero = self.constant(Ty::F32, 0, inst.machine.offset)?;
        let product = || self.legacy_products.get(&site).copied().ok_or_else(missing);
        let out = target.unwrap_or_else(|| writer.id());
        match known {
            KnownOperands::Nothing | KnownOperands::Zero => {
                writer.op(OP_COPY_OBJECT, &[self.f32_type, out, zero]);
            }
            KnownOperands::Square => {
                let product = product()?;
                writer.op(OP_FMUL, &[self.f32_type, product, left, left]);
                writer.op(OP_COPY_OBJECT, &[self.f32_type, out, product]);
            }
            KnownOperands::Factor(index) => {
                // Integer test and select, so that no driver rule about the sign of a
                // float zero applies.
                let product = product()?;
                let other = if index == 0 { right } else { left };
                let abs_mask = self.constant(Ty::U32, ABS_MASK, inst.machine.offset)?;
                let min_normal = self.constant(Ty::U32, MIN_NORMAL, inst.machine.offset)?;
                let no_bits = self.zero;
                let bits = value(writer, OP_BITCAST, self.u32_type, &[other]);
                let magnitude = value(writer, OP_BITWISE_AND, self.u32_type, &[bits, abs_mask]);
                let is_zero = value(
                    writer,
                    OP_U_LESS_THAN,
                    self.bool_type,
                    &[magnitude, min_normal],
                );
                writer.op(OP_FMUL, &[self.f32_type, product, left, right]);
                let product_bits = value(writer, OP_BITCAST, self.u32_type, &[product]);
                let chosen = value(
                    writer,
                    OP_SELECT,
                    self.u32_type,
                    &[is_zero, no_bits, product_bits],
                );
                writer.op(OP_BITCAST, &[self.f32_type, out, chosen]);
            }
        }
        Ok(Some(out))
    }
}
