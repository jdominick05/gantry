//! Shared VALU operand, SDWA, source/output modifier, and clamp helpers.
use super::*;

impl StageEmit<'_> {
    /// Read a VALU operand and apply SDWA source selectors (`src_sel`/`sext`)
    /// and/or `abs`/`neg` modifiers when `want == Ty::F32` (in RDNA2 order:
    /// `abs` first, then `neg`).
    pub(in crate::spirv::emit_stage) fn valu_operand(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        index: usize,
        source: Operand,
        want: Ty,
        inst: &Inst,
    ) -> Result<u32, ShaderError> {
        let id = self.operand(writer, defined, source, want, inst)?;
        self.apply_valu_src_mods(writer, id, index, want, want == Ty::F32, inst)
    }

    /// Apply bitwise `abs`/`neg` on raw 32-bit IEEE-754 bits (`abs` first, then
    /// `neg`), preserving `-0.0`, `NaN` payloads, and denormals without relying
    /// on `SignedZeroInfNanPreserve`.
    pub(in crate::spirv::emit_stage) fn apply_abs_neg_bits(
        &self,
        writer: &mut Writer,
        bits: u32,
        abs: bool,
        neg: bool,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        if !abs && !neg {
            return Ok(bits);
        }
        if abs && neg {
            // `-(abs(x))` sets the sign bit unconditionally.
            let sign_bit = self.constant(Ty::U32, SIGN_BIT, offset)?;
            let res = writer.id();
            writer.op(OP_BITWISE_OR, &[self.u32_type, res, bits, sign_bit]);
            Ok(res)
        } else if abs {
            let abs_mask = self.constant(Ty::U32, ABS_MASK, offset)?;
            let res = writer.id();
            writer.op(OP_BITWISE_AND, &[self.u32_type, res, bits, abs_mask]);
            Ok(res)
        } else {
            let sign_bit = self.constant(Ty::U32, SIGN_BIT, offset)?;
            let res = writer.id();
            writer.op(OP_BITWISE_XOR, &[self.u32_type, res, bits, sign_bit]);
            Ok(res)
        }
    }

    /// Extract and optionally sign-extend an SDWA source sub-dword (`BYTE_0..3`,
    /// `WORD_0..1`, `DWORD`) from a 32-bit `u32` value.
    pub(in crate::spirv::emit_stage) fn apply_sdwa_src_bits(
        &self,
        writer: &mut Writer,
        bits: u32,
        sel: u8,
        sext: bool,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let (shift, width, mask) = match sel {
            0..=3 => (8 * u32::from(sel), 8u32, 0xFFu32),
            4..=5 => (16 * u32::from(sel - 4), 16u32, 0xFFFFu32),
            6 => return Ok(bits),
            _ => {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "valu modifier",
                });
            }
        };
        if sext {
            let left_shift = 32 - width - shift;
            let right_shift = 32 - width;
            let top = if left_shift == 0 {
                bits
            } else {
                let shl = self.constant(Ty::U32, left_shift, offset)?;
                let id = writer.id();
                writer.op(OP_SHIFT_LEFT_LOGICAL, &[self.u32_type, id, bits, shl]);
                id
            };
            let shr = self.constant(Ty::U32, right_shift, offset)?;
            let res = writer.id();
            writer.op(OP_SHIFT_RIGHT_ARITHMETIC, &[self.u32_type, res, top, shr]);
            Ok(res)
        } else {
            let shifted = if shift == 0 {
                bits
            } else {
                let shr = self.constant(Ty::U32, shift, offset)?;
                let id = writer.id();
                writer.op(OP_SHIFT_RIGHT_LOGICAL, &[self.u32_type, id, bits, shr]);
                id
            };
            let mask_id = self.constant(Ty::U32, mask, offset)?;
            let res = writer.id();
            writer.op(OP_BITWISE_AND, &[self.u32_type, res, shifted, mask_id]);
            Ok(res)
        }
    }

    /// Apply SDWA source selection/sign-extension and/or float `abs`/`neg`
    /// modifiers to an already-loaded operand `id` of type `ty`.
    pub(in crate::spirv::emit_stage) fn apply_valu_src_mods(
        &self,
        writer: &mut Writer,
        id: u32,
        index: usize,
        ty: Ty,
        apply_float_mods: bool,
        inst: &Inst,
    ) -> Result<u32, ShaderError> {
        let Fields::Valu(value) = &inst.fields else {
            return Ok(id);
        };
        let sdwa_src = value
            .sdwa
            .filter(|_| index < sdwa_src_count(inst))
            .map(|sdwa| (sdwa.src_sel[index], (sdwa.sext >> index) & 1 != 0))
            .filter(|&(sel, _)| sel != 6);
        let abs = apply_float_mods && ((value.abs >> index) & 1 != 0);
        let neg = apply_float_mods && ((value.neg >> index) & 1 != 0);
        if sdwa_src.is_none() && !abs && !neg {
            return Ok(id);
        }
        let offset = inst.machine.offset;
        let mut bits = self.coerce(writer, id, ty, Ty::U32);
        if let Some((sel, sext)) = sdwa_src {
            bits = self.apply_sdwa_src_bits(writer, bits, sel, sext, offset)?;
        }
        bits = self.apply_abs_neg_bits(writer, bits, abs, neg, offset)?;
        Ok(self.coerce(writer, bits, Ty::U32, ty))
    }

    /// Read the old destination VGPR as `Ty::U32` when SDWA `dst_unused ==
    /// PRESERVE` and `dst_sel != DWORD`.
    pub(in crate::spirv::emit_stage) fn read_old_dst_u32(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        offset: usize,
    ) -> Result<Option<u32>, ShaderError> {
        let Fields::Valu(value) = &inst.fields else {
            return Ok(None);
        };
        let Some(sdwa) = value.sdwa else {
            return Ok(None);
        };
        if sdwa.dst_sel == 6 || sdwa.dst_unused != 2 {
            return Ok(None);
        }
        let Some(&(reg, dst_val)) = inst.writes.iter().find(|(reg, _)| matches!(reg, Reg::V(_)))
        else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "valu modifier",
            });
        };
        if matches!(sdwa.dst_sel, 4 | 5)
            && !matches!(
                inst.name(),
                "v_fmac_f32" | "v_fmac_legacy_f32" | "v_mac_f32" | "v_fmac_f16" | "v_pk_fmac_f16"
            )
            && self
                .half_live
                .kept_half_dead(inst, dst_val, sdwa.dst_sel == 5)
        {
            return Ok(Some(self.zero));
        }
        let old = inst.read(reg).ok_or(ShaderError::Unsupported {
            offset,
            what: "old value",
        })?;
        if !defined.contains(&old)
            || (self.helper_lane_policy == HelperLanePolicy::Approximate && self.pc_rel.is_pc(old))
        {
            if self.helper_lane_policy == HelperLanePolicy::Approximate && self.pc_rel.is_pc(old) {
                return Ok(Some(self.zero));
            }
            return Err(ShaderError::Unsupported {
                offset,
                what: "old value is not defined",
            });
        }
        Ok(Some(self.coerce(
            writer,
            self.slot(old, offset)?,
            self.ty(old),
            Ty::U32,
        )))
    }

    /// Apply SDWA destination selection (`BYTE_0..3`, `WORD_0..1`, `DWORD`) and
    /// `dst_unused` (`0 = PAD`, `1 = SEXT`, `2 = PRESERVE`) on a 32-bit `u32`
    /// result, writing into `target` if provided.
    pub(in crate::spirv::emit_stage) fn apply_sdwa_dst_bits(
        &self,
        writer: &mut Writer,
        val: u32,
        sdwa: crate::gfx10::Sdwa,
        old_u32: Option<u32>,
        target: Option<u32>,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let (shift, width, mask, preserve_mask) = match sdwa.dst_sel {
            0..=3 => {
                let shift = 8 * u32::from(sdwa.dst_sel);
                (shift, 8u32, 0xFFu32, !(0xFFu32 << shift))
            }
            4..=5 => {
                let shift = 16 * u32::from(sdwa.dst_sel - 4);
                (shift, 16u32, 0xFFFFu32, !(0xFFFFu32 << shift))
            }
            6 => {
                if let Some(target) = target {
                    writer.op(OP_COPY_OBJECT, &[self.u32_type, target, val]);
                    return Ok(target);
                }
                return Ok(val);
            }
            _ => {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "valu modifier",
                });
            }
        };
        let out = target.unwrap_or_else(|| writer.id());
        match sdwa.dst_unused {
            0 => {
                let mask_id = self.constant(Ty::U32, mask, offset)?;
                if shift == 0 {
                    writer.op(OP_BITWISE_AND, &[self.u32_type, out, val, mask_id]);
                } else {
                    let low = writer.id();
                    writer.op(OP_BITWISE_AND, &[self.u32_type, low, val, mask_id]);
                    let shl = self.constant(Ty::U32, shift, offset)?;
                    writer.op(OP_SHIFT_LEFT_LOGICAL, &[self.u32_type, out, low, shl]);
                }
            }
            1 => {
                let left_shift = 32 - width;
                let right_shift = 32 - width - shift;
                let shl = self.constant(Ty::U32, left_shift, offset)?;
                if right_shift == 0 {
                    writer.op(OP_SHIFT_LEFT_LOGICAL, &[self.u32_type, out, val, shl]);
                } else {
                    let top = writer.id();
                    writer.op(OP_SHIFT_LEFT_LOGICAL, &[self.u32_type, top, val, shl]);
                    let shr = self.constant(Ty::U32, right_shift, offset)?;
                    writer.op(OP_SHIFT_RIGHT_ARITHMETIC, &[self.u32_type, out, top, shr]);
                }
            }
            2 => {
                let old = old_u32.ok_or(ShaderError::Unsupported {
                    offset,
                    what: "old value",
                })?;
                let mask_id = self.constant(Ty::U32, mask, offset)?;
                let low = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, low, val, mask_id]);
                let placed = if shift == 0 {
                    low
                } else {
                    let shl = self.constant(Ty::U32, shift, offset)?;
                    let id = writer.id();
                    writer.op(OP_SHIFT_LEFT_LOGICAL, &[self.u32_type, id, low, shl]);
                    id
                };
                let keep_mask = self.constant(Ty::U32, preserve_mask, offset)?;
                let kept = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, kept, old, keep_mask]);
                writer.op(OP_BITWISE_OR, &[self.u32_type, out, kept, placed]);
            }
            _ => {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "valu modifier",
                });
            }
        }
        Ok(out)
    }

    /// Apply GFX10.3 `f32` output modifiers in ISA order: `omod` (`*2.0`,
    /// `*4.0`, `*0.5`) BEFORE `clamp` (`[0.0, 1.0]`).
    pub(in crate::spirv::emit_stage) fn apply_f32_output_mods(
        &self,
        writer: &mut Writer,
        mut id: u32,
        value: &crate::gfx10::Valu,
        target: Option<u32>,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        if let Some(scale_bits) = omod_scale(value.omod) {
            let scale = self.constant(Ty::F32, scale_bits, offset)?;
            let scaled = if !value.clamp {
                target.unwrap_or_else(|| writer.id())
            } else {
                writer.id()
            };
            writer.op(OP_FMUL, &[self.f32_type, scaled, id, scale]);
            id = scaled;
        }
        if value.clamp {
            let clamped = target.unwrap_or_else(|| writer.id());
            self.clamp_f32_to(writer, id, clamped, offset)?;
            id = clamped;
        }
        Ok(id)
    }

    /// Apply `f32` output modifiers (`omod` then `clamp`) and SDWA destination
    /// selection (`dst_sel`/`dst_unused`), writing the final value into `target`.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::spirv::emit_stage) fn apply_valu_post(
        &self,
        writer: &mut Writer,
        id: u32,
        ty: Ty,
        value: &crate::gfx10::Valu,
        old_u32: Option<u32>,
        target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let has_f32_mods = ty == Ty::F32 && (value.omod != 0 || value.clamp);
        let sdwa_dst = value.sdwa.filter(|sdwa| sdwa.dst_sel != 6);
        match (has_f32_mods, sdwa_dst) {
            (false, None) => Ok(()),
            (true, None) => {
                self.apply_f32_output_mods(writer, id, value, Some(target), offset)?;
                Ok(())
            }
            (_, Some(sdwa)) => {
                let val = if has_f32_mods {
                    self.apply_f32_output_mods(writer, id, value, None, offset)?
                } else {
                    id
                };
                let bits = self.coerce(writer, val, ty, Ty::U32);
                if ty == Ty::U32 {
                    self.apply_sdwa_dst_bits(writer, bits, sdwa, old_u32, Some(target), offset)?;
                } else {
                    let masked =
                        self.apply_sdwa_dst_bits(writer, bits, sdwa, old_u32, None, offset)?;
                    writer.op(OP_BITCAST, &[self.type_id(ty), target, masked]);
                }
                Ok(())
            }
        }
    }

    /// Clamp an `f32` value to `[0.0, 1.0]` with RDNA2 IEEE semantics:
    /// `NaN -> +0.0`, `-0.0 -> +0.0`, `< 0.0 -> +0.0`, `> 1.0 -> 1.0`.
    /// Implemented on raw IEEE-754 bits via signed integer comparisons so
    /// `-0.0` and `NaN` behave identically regardless of `SignedZeroInfNanPreserve`.
    pub(in crate::spirv::emit_stage) fn clamp_f32_to(
        &self,
        writer: &mut Writer,
        id: u32,
        target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let inf_bits = self.constant(Ty::U32, INF_BITS, offset)?;
        let one_bits = self.constant(Ty::U32, 1.0f32.to_bits(), offset)?;
        let bits = writer.id();
        writer.op(OP_BITCAST, &[self.u32_type, bits, id]);
        // Negative values (including -0.0, -Inf, and negative NaNs) all have
        // `i32(bits) <= 0`; positive NaNs have `i32(bits) > 0x7F80_0000`.
        let le_zero = writer.id();
        writer.op(
            OP_S_LESS_THAN_EQUAL,
            &[self.bool_type, le_zero, bits, self.zero],
        );
        let pos_nan = writer.id();
        writer.op(
            OP_S_GREATER_THAN,
            &[self.bool_type, pos_nan, bits, inf_bits],
        );
        let to_zero = writer.id();
        writer.op(OP_LOGICAL_OR, &[self.bool_type, to_zero, le_zero, pos_nan]);
        let ge_one = writer.id();
        writer.op(
            OP_S_GREATER_THAN_EQUAL,
            &[self.bool_type, ge_one, bits, one_bits],
        );
        let hi_clamped = writer.id();
        writer.op(
            OP_SELECT,
            &[self.u32_type, hi_clamped, ge_one, one_bits, bits],
        );
        let clamped = writer.id();
        writer.op(
            OP_SELECT,
            &[self.u32_type, clamped, to_zero, self.zero, hi_clamped],
        );
        writer.op(OP_BITCAST, &[self.f32_type, target, clamped]);
        Ok(())
    }
}
