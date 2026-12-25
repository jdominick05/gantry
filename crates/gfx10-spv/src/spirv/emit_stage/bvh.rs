//! Lowering for `image_bvh_intersect_ray` and `image_bvh64_intersect_ray`.
//!
//! Under the default [`BvhMode::Refuse`], both opcodes refuse by their exact
//! ISA name so existing callers and SPIR-V outputs stay unchanged. Under
//! explicit opt-in [`BvhMode::StubMiss`] and [`BvhMode::Software`], the emitter
//! runs the shared public RDNA 2 §8.2.10 static restriction checks, T#
//! descriptor checks (including `TYPE = 8` when constant), and sequential/NSA
//! address VGPR checks. [`BvhMode::StubMiss`] then writes `0xFFFF_FFFF`
//! (`INVALID_NODE`) into all four destination VGPRs (EXEC-masked when EXEC is
//! modelled), while [`BvhMode::Software`] fails closed with `"bvh node spec"`
//! in RFC 0017 BV1 (never falling through to `StubMiss`).

use super::*;

impl StageEmit<'_> {
    pub(super) fn image_bvh_intersect(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        wide: bool,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        match self.bvh_mode {
            BvhMode::Refuse => {
                return Err(ShaderError::Unsupported { offset, what: name });
            }
            BvhMode::StubMiss | BvhMode::Software(_) => {}
        }
        let Fields::Image {
            data,
            addr,
            rsrc,
            dmask,
            dim,
            unorm,
            r128,
            a16,
            d16,
            tfe,
            lwe,
            ..
        } = &inst.fields
        else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };

        if *dmask != 0xF {
            return Err(ShaderError::Unsupported {
                offset,
                what: "bvh dmask",
            });
        }
        if *d16 {
            return Err(ShaderError::Unsupported {
                offset,
                what: "bvh d16",
            });
        }
        if !*r128 {
            return Err(ShaderError::Unsupported {
                offset,
                what: "bvh r128",
            });
        }
        if !*unorm {
            return Err(ShaderError::Unsupported {
                offset,
                what: "bvh unorm",
            });
        }
        if *dim != 0 {
            return Err(ShaderError::Unsupported {
                offset,
                what: "bvh dim",
            });
        }
        if *tfe || *lwe {
            return Err(ShaderError::Unsupported {
                offset,
                what: "bvh tfe lwe",
            });
        }

        let Operand::Scalar {
            code: rsrc_base,
            dwords: 4,
        } = *rsrc
        else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "bvh descriptor",
            });
        };
        if self.masked_bvh_refused(inst, rsrc_base) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "bvh masked descriptor",
            });
        }

        let mut const_words = [0u32; 4];
        let mut all_const = true;
        for i in 0..4u8 {
            let code = rsrc_base.checked_add(i).ok_or(ShaderError::Unsupported {
                offset,
                what: "bvh descriptor",
            })?;
            let value = self.check_bvh_sgpr(defined, inst, code, offset)?;
            if let Some(&bits) = self.const_u32.get(&value) {
                const_words[usize::from(i)] = bits;
            } else {
                all_const = false;
            }
        }
        if all_const && (const_words[3] >> 28) != 8 {
            return Err(ShaderError::Unsupported {
                offset,
                what: "bvh descriptor type",
            });
        }

        let expected_addr_dwords = match (wide, *a16) {
            (false, false) => 11,
            (false, true) => 8,
            (true, false) => 12,
            (true, true) => 9,
        };
        let addr_regs = flatten_bvh_addr(addr, expected_addr_dwords, offset)?;
        for reg in addr_regs {
            let value = inst.read(Reg::V(reg)).ok_or(ShaderError::Unsupported {
                offset,
                what: "image address",
            })?;
            if !defined.contains(&value) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "image address is not defined",
                });
            }
            if self.ty(value) == Ty::Bool {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "raw mask read",
                });
            }
            let _ = self.slot(value, offset)?;
        }

        let Operand::Vector {
            reg: vdst,
            dwords: 4,
        } = *data
        else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "bvh destination",
            });
        };
        if inst.writes.len() != 4 {
            return Err(ShaderError::Unsupported {
                offset,
                what: "bvh destination",
            });
        }

        let mut dst_values = [None; 4];
        for (i, slot) in dst_values.iter_mut().enumerate() {
            let dst_reg = Reg::V(vdst.checked_add(i as u8).ok_or(ShaderError::Unsupported {
                offset,
                what: "bvh destination",
            })?);
            let Some(&(_, value)) = inst.writes.iter().find(|&&(reg, _)| reg == dst_reg) else {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "bvh destination",
                });
            };
            *slot = Some(value);
        }

        if let BvhMode::Software(_spec) = self.bvh_mode {
            // BV1 fails closed for every statically valid site (even when a
            // caller passes a nominally populated BvhSpec) until BV2/BV3
            // software node-test arithmetic lands; never fall through to
            // StubMiss.
            return Err(ShaderError::Unsupported {
                offset,
                what: "bvh node spec",
            });
        }

        let miss = self.constant(Ty::U32, u32::MAX, offset)?;
        for value in dst_values.into_iter().flatten() {
            let ty = self.ty(value);
            let dst = self.slot(value, offset)?;
            if !self.uses_exec {
                self.put(writer, dst, miss, Ty::U32, ty);
            }
            self.finish_vector(writer, defined, inst, value, miss, ty)?;
        }
        Ok(())
    }

    fn masked_bvh_refused(&self, inst: &Inst, rsrc_base: u8) -> bool {
        if !self.uses_exec || !memory_guard_needed(self.program, inst) {
            return false;
        }
        (0..4u8).any(|i| {
            rsrc_base
                .checked_add(i)
                .and_then(|c| inst.read(Reg::S(c)))
                .is_none_or(|value| self.lane_varying.contains(&value))
        })
    }

    fn check_bvh_sgpr(
        &self,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        code: u8,
        offset: usize,
    ) -> Result<Value, ShaderError> {
        let value = inst.read(Reg::S(code)).ok_or(ShaderError::Unsupported {
            offset,
            what: "bvh descriptor",
        })?;
        if !defined.contains(&value) || self.scratch_undef_sgprs.contains(&value) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "bvh descriptor is not defined",
            });
        }
        if self.ty(value) == Ty::Bool {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask read",
            });
        }
        let _ = self.slot(value, offset)?;
        Ok(value)
    }
}

fn flatten_bvh_addr(
    addr: &[Operand],
    expected_dwords: u8,
    offset: usize,
) -> Result<Vec<u8>, ShaderError> {
    let bad = || ShaderError::Unsupported {
        offset,
        what: "image address",
    };
    let mut regs = Vec::with_capacity(usize::from(expected_dwords));
    for op in addr {
        let Operand::Vector { reg, dwords } = *op else {
            return Err(bad());
        };
        if dwords == 0 {
            return Err(bad());
        }
        for i in 0..dwords {
            regs.push(reg.checked_add(i).ok_or_else(bad)?);
        }
    }
    if regs.len() != usize::from(expected_dwords) {
        return Err(bad());
    }
    Ok(regs)
}
