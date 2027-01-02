//! Address construction and buffer descriptor decoding helpers.
use super::*;

/// Whether only an immediate is added to a `global_*` access's base: it has
/// no SGPR pair, so the VGPR pair is the base. A base of 0 is skipped only
/// there: a zero SGPR pair with a whole address in the lane register is a
/// legal way to address memory.
pub(in crate::spirv::emit_stage) fn base_only(inst: &Inst) -> bool {
    matches!(
        &inst.fields,
        Fields::Flat { saddr: Some(Operand::Scalar { code, .. }), .. }
            if *code == crate::gfx10::NULL
    )
}

impl StageEmit<'_> {
    pub(in crate::spirv::emit_stage) fn pack_u64(
        &self,
        writer: &mut Writer,
        low: u32,
        high: u32,
    ) -> u32 {
        const OP_U_CONVERT: u32 = 113;
        const OP_SHIFT_LEFT: u32 = 196;
        const OP_BITWISE_OR: u32 = 197;

        let low64 = writer.id();
        writer.op(OP_U_CONVERT, &[self.u64_type, low64, low]);
        let high64 = writer.id();
        writer.op(OP_U_CONVERT, &[self.u64_type, high64, high]);
        let shifted = writer.id();
        writer.op(
            OP_SHIFT_LEFT,
            &[self.u64_type, shifted, high64, self.shift32],
        );
        let address = writer.id();
        writer.op(OP_BITWISE_OR, &[self.u64_type, address, shifted, low64]);
        address
    }

    pub(in crate::spirv::emit_stage) fn mask_dword(
        &self,
        writer: &mut Writer,
        id: u32,
        bits: u32,
        at: usize,
    ) -> Result<u32, ShaderError> {
        let mask = *self
            .u32_constants
            .get(&bits)
            .ok_or(ShaderError::Unsupported {
                offset: at,
                what: "address mask",
            })?;
        let masked = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, masked, id, mask]);
        Ok(masked)
    }

    /// 64-bit address of a global access, `saddr pair + vaddr + offset`, and
    /// its base where there is no SGPR pair: the VGPR pair.
    ///
    /// `high_mask` is applied to the pair's high dword before it becomes the
    /// address's upper half. A V# packs its high 16 address bits in the low
    /// half of the second dword and its stride above them, so a buffer
    /// descriptor passes `Some(0xFFFF)`; a plain 64-bit address passes `None`.
    /// `low_mask` is applied to the low dword first: SMEM and every V# ignore
    /// the low two bits of every address component for a dword access, so
    /// those paths pass `Some(!3)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn global_address(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        saddr: u8,
        addr: Option<&Operand>,
        offset: i64,
        at: usize,
        high_mask: Option<u32>,
        low_mask: Option<u32>,
    ) -> Result<(u32, Option<u32>), ShaderError> {
        const OP_IADD: u32 = 128;
        const OP_U_CONVERT: u32 = 113;

        let read = |writer: &mut Writer, reg: Reg| -> Result<u32, ShaderError> {
            let value = inst.read(reg).ok_or(ShaderError::Unsupported {
                offset: at,
                what: "address component",
            })?;
            if !defined.contains(&value) || self.scratch_undef_sgprs.contains(&value) {
                return Err(ShaderError::Unsupported {
                    offset: at,
                    what: "address component is not defined",
                });
            }
            // A saved mask pair is not a pair of address dwords.
            if self.ty(value) == Ty::Bool {
                return Err(ShaderError::Unsupported {
                    offset: at,
                    what: "raw mask read",
                });
            }
            let slot = self.slot(value, at)?;
            Ok(self.coerce(writer, slot, self.ty(value), Ty::U32))
        };
        let (base, mut address) = if saddr == crate::gfx10::NULL {
            if high_mask.is_some() || low_mask.is_some() {
                return Err(ShaderError::Unsupported {
                    offset: at,
                    what: "global access without an sgpr base",
                });
            }
            let Some(Operand::Vector { reg, .. }) = addr else {
                return Err(ShaderError::Unsupported {
                    offset: at,
                    what: "address offset",
                });
            };
            let low = read(writer, Reg::V(*reg))?;
            let high_reg = reg.checked_add(1).ok_or(ShaderError::Unsupported {
                offset: at,
                what: "address component",
            })?;
            let high = read(writer, Reg::V(high_reg))?;
            let pointer = self.pack_u64(writer, low, high);
            (Some(pointer), pointer)
        } else {
            let low = read(writer, Reg::S(saddr))?;
            let low = match low_mask {
                Some(bits) => self.mask_dword(writer, low, bits, at)?,
                None => low,
            };
            let high_reg = saddr.checked_add(1).ok_or(ShaderError::Unsupported {
                offset: at,
                what: "address component",
            })?;
            let high = read(writer, Reg::S(high_reg))?;
            let high = match high_mask {
                Some(bits) => self.mask_dword(writer, high, bits, at)?,
                None => high,
            };
            let mut address = self.pack_u64(writer, low, high);
            if high_mask == Some(0xFFFF) {
                address = self.sign_extend_48bit(writer, address, at)?;
            }

            let lane = match addr {
                Some(Operand::Vector { reg, .. }) => Some(*reg),
                Some(_) => {
                    return Err(ShaderError::Unsupported {
                        offset: at,
                        what: "address offset",
                    });
                }
                None => None,
            };
            if let Some(reg) = lane {
                let value = inst.read(Reg::V(reg)).ok_or(ShaderError::Unsupported {
                    offset: at,
                    what: "address offset",
                })?;
                if !defined.contains(&value) {
                    return Err(ShaderError::Unsupported {
                        offset: at,
                        what: "address offset is not defined",
                    });
                }
                if self.ty(value) == Ty::Bool {
                    return Err(ShaderError::Unsupported {
                        offset: at,
                        what: "raw mask read",
                    });
                }
                let lane = self.slot(value, at)?;
                // The per-lane address is dword bits; reinterpret an f32 value
                // before widening it to the 64-bit address.
                let lane = self.coerce(writer, lane, self.ty(value), Ty::U32);
                let lane64 = writer.id();
                writer.op(OP_U_CONVERT, &[self.u64_type, lane64, lane]);
                let sum = writer.id();
                writer.op(OP_IADD, &[self.u64_type, sum, address, lane64]);
                address = sum;
            }
            (None, address)
        };
        if offset != 0 {
            // The 12-bit immediate is a byte offset in the address space:
            // sign-extended to 64 bits, so a negative one borrows through the
            // low dword as the hardware does.
            let addend =
                *self
                    .u64_constants
                    .get(&(offset as u64))
                    .ok_or(ShaderError::Unsupported {
                        offset: at,
                        what: "global offset",
                    })?;
            let sum = writer.id();
            writer.op(OP_IADD, &[self.u64_type, sum, address, addend]);
            address = sum;
        }
        Ok((address, base))
    }

    /// Address of an SMEM access: `base pair + immediate + soffset`. The
    /// immediate is a signed byte offset; its low two bits are ignored, as
    /// the dword-aligned S_LOAD ignores them, and it is sign-extended to 64
    /// bits so a negative one borrows with the address. The register offset
    /// is added.
    pub(super) fn smem_address(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        base: u8,
        soffset: &Operand,
        immediate: i32,
        at: usize,
    ) -> Result<u32, ShaderError> {
        let base_class = inst
            .read(Reg::S(base))
            .and_then(|value| self.root_ptrs.get(&value))
            .copied();
        // A heap pointer takes the guarded path in `smem_load`; a high-half
        // heap SGPR is not an SMEM base.
        if let Some(class @ (PtrClass::Heap(_) | PtrClass::HeapHi(_))) = base_class {
            return Err(ShaderError::Unsupported {
                offset: at,
                what: class.read_as_data(),
            });
        }
        let base_hi = base.checked_add(1).ok_or(ShaderError::Unsupported {
            offset: at,
            what: "address component",
        })?;
        let address = if let Some(PtrClass::Table(member_index)) = base_class {
            let hi_val = inst
                .read(Reg::S(base_hi))
                .ok_or(ShaderError::Unsupported {
                    offset: at,
                    what: "address component",
                })?;
            if !defined.contains(&hi_val) || self.scratch_undef_sgprs.contains(&hi_val) {
                return Err(ShaderError::Unsupported {
                    offset: at,
                    what: "address component is not defined",
                });
            }
            let hi_is_pc_zero = self.is_pc_zero_hi(hi_val);
            if !hi_is_pc_zero {
                if let Some(class) = self.root_ptrs.get(&hi_val) {
                    return Err(ShaderError::Unsupported {
                        offset: at,
                        what: class.read_as_data(),
                    });
                }
                if !self.const_u32.contains_key(&hi_val) {
                    return Err(ShaderError::Unsupported {
                        offset: at,
                        what: PtrClass::Table(member_index).high_word(),
                    });
                }
            }
            let &(lo, hi) = self
                .table_addr_parts
                .get(&member_index)
                .ok_or(ShaderError::Malformed("table pointer missing push address"))?;
            let lo = self.mask_dword(writer, lo, 0xFFFF_FFFC, at)?;
            self.pack_u64(writer, lo, hi)
        } else if self.is_non_pc_base_with_pc_zero_hi(inst, base) {
            let hi_val = inst.read(Reg::S(base_hi)).ok_or(ShaderError::Unsupported {
                offset: at,
                what: "address component",
            })?;
            if !defined.contains(&hi_val) || self.scratch_undef_sgprs.contains(&hi_val) {
                return Err(ShaderError::Unsupported {
                    offset: at,
                    what: "address component is not defined",
                });
            }
            let lo_val = inst.read(Reg::S(base)).ok_or(ShaderError::Unsupported {
                offset: at,
                what: "address component",
            })?;
            if !defined.contains(&lo_val) || self.scratch_undef_sgprs.contains(&lo_val) {
                return Err(ShaderError::Unsupported {
                    offset: at,
                    what: "address component is not defined",
                });
            }
            if self.ty(lo_val) == Ty::Bool {
                return Err(ShaderError::Unsupported {
                    offset: at,
                    what: "raw mask read",
                });
            }
            let low = self.slot(lo_val, at)?;
            let low = self.coerce(writer, low, self.ty(lo_val), Ty::U32);
            let low = self.mask_dword(writer, low, 0xFFFF_FFFC, at)?;
            self.pack_u64(writer, low, self.zero)
        } else {
            if let Some(class) = inst
                .read(Reg::S(base_hi))
                .and_then(|value| self.root_ptrs.get(&value))
            {
                return Err(ShaderError::Unsupported {
                    offset: at,
                    what: class.read_as_data(),
                });
            }
            self.global_address(
                writer,
                defined,
                inst,
                base,
                None,
                0,
                at,
                None,
                Some(0xFFFF_FFFC),
            )?
            .0
        };
        let address = self.immediate_address(writer, address, immediate, at)?;
        let Operand::Scalar { code, .. } = soffset else {
            return Err(ShaderError::Unsupported {
                offset: at,
                what: "smem soffset",
            });
        };
        // On GFX10 only SGPR_NULL means "no register offset". 0x7F is
        // exec_hi, which the mask check below refuses.
        if *code == crate::gfx10::NULL {
            return Ok(address);
        }
        if is_exec_reg(Reg::S(*code)) {
            return Err(ShaderError::Unsupported {
                offset: at,
                what: "smem soffset",
            });
        }
        let value = inst.read(Reg::S(*code)).ok_or(ShaderError::Unsupported {
            offset: at,
            what: "smem soffset",
        })?;
        if !defined.contains(&value) || self.scratch_undef_sgprs.contains(&value) {
            return Err(ShaderError::Unsupported {
                offset: at,
                what: "smem soffset is not defined",
            });
        }
        if let Some(class) = self.root_ptrs.get(&value) {
            return Err(ShaderError::Unsupported {
                offset: at,
                what: class.arithmetic(),
            });
        }
        if self.ty(value) == Ty::Bool {
            return Err(ShaderError::Unsupported {
                offset: at,
                what: "raw mask read",
            });
        }
        let offset = self.slot(value, at)?;
        // Every component of an SMEM address has its low two bits ignored
        // for a dword access; the base pair is masked by `global_address`
        // and the immediate by `immediate_address`, so the register offset
        // is masked here before it joins the sum.
        let mask = *self
            .u32_constants
            .get(&0xFFFF_FFFC)
            .ok_or(ShaderError::Unsupported {
                offset: at,
                what: "smem soffset",
            })?;
        let aligned = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, aligned, offset, mask]);
        let offset64 = writer.id();
        writer.op(OP_U_CONVERT, &[self.u64_type, offset64, aligned]);
        let sum = writer.id();
        writer.op(OP_IADD, &[self.u64_type, sum, address, offset64]);
        Ok(sum)
    }

    /// Join an SMEM immediate to an address. The immediate is a signed byte
    /// offset whose low two bits the ISA ignores, so it is dword-aligned and
    /// sign-extended to 64 bits: a negative one borrows from the address's
    /// high dword.
    fn immediate_address(
        &self,
        writer: &mut Writer,
        address: u32,
        immediate: i32,
        at: usize,
    ) -> Result<u32, ShaderError> {
        let immediate = immediate & !3;
        if immediate == 0 {
            return Ok(address);
        }
        let bits = i64::from(immediate) as u64;
        let constant = *self
            .u64_constants
            .get(&bits)
            .ok_or(ShaderError::Unsupported {
                offset: at,
                what: "smem offset",
            })?;
        let sum = writer.id();
        writer.op(OP_IADD, &[self.u64_type, sum, address, constant]);
        Ok(sum)
    }

    /// Sign-extend bit 47 of a 48-bit V# base address into bits 63:48 so
    /// high-half canonical addresses (`0xFFFF_8000_0000_0000..`) reconstruct
    /// their upper 16 bits.
    pub(in crate::spirv::emit_stage) fn sign_extend_48bit(
        &self,
        writer: &mut Writer,
        address: u32,
        at: usize,
    ) -> Result<u32, ShaderError> {
        let shift16 = self.constant(Ty::U32, 16, at)?;
        let shl = writer.id();
        writer.op(
            OP_SHIFT_LEFT_LOGICAL,
            &[self.u64_type, shl, address, shift16],
        );
        let sra = writer.id();
        writer.op(
            OP_SHIFT_RIGHT_ARITHMETIC,
            &[self.u64_type, sra, shl, shift16],
        );
        Ok(sra)
    }

    /// The masked base address of a buffer descriptor. A V# packs the high
    /// 16 address bits in the low half of its second dword and the stride in
    /// bits 29:16 of that word, so the address takes only the low 16 bits.
    fn buffer_base(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        base: u8,
        align_bytes: u32,
        at: usize,
    ) -> Result<u32, ShaderError> {
        let align_mask = match align_bytes {
            1 => None,
            2 => Some(0xFFFF_FFFE),
            _ => Some(0xFFFF_FFFC),
        };
        let (address, _) = self.global_address(
            writer,
            defined,
            inst,
            base,
            None,
            0,
            at,
            Some(0xFFFF),
            align_mask,
        )?;
        Ok(address)
    }

    /// Read an SGPR dword as a `u32` slot, verifying it is defined and not a
    /// boolean lane mask.
    pub(in crate::spirv::emit_stage) fn read_scalar_u32(
        &self,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        reg: u8,
        at: usize,
        missing: &'static str,
        undefined: &'static str,
    ) -> Result<u32, ShaderError> {
        let value = inst.read(Reg::S(reg)).ok_or(ShaderError::Unsupported {
            offset: at,
            what: missing,
        })?;
        if !defined.contains(&value) || self.scratch_undef_sgprs.contains(&value) {
            return Err(ShaderError::Unsupported {
                offset: at,
                what: undefined,
            });
        }
        if self.ty(value) == Ty::Bool {
            return Err(ShaderError::Unsupported {
                offset: at,
                what: "raw mask read",
            });
        }
        self.slot(value, at)
    }

    /// The raw `u32` slot of a buffer `soffset` (an SGPR or an inline integer
    /// constant `129..=208`), or `None` for `SGPR_NULL` / inline `0` (`128`:
    /// "no register offset"). The ISA's scalar offset is an unsigned 32-bit
    /// byte offset joining the final address (RDNA2 ISA §8.1.5 / §7.2.1); on
    /// the bounds side it counts in the raw-mode byte check (Table 35 mode 3:
    /// "num_records is reduced by sgpr_offset", the full value) and in SMEM's
    /// checked offset (section 7.2.1), and stays outside the structured checks
    /// (`mubuf_bounds` / `smem_buffer_load` apply it). Inline float constants,
    /// `Literal`, `vccz`/`execz`, VCC/EXEC, non-scalar operands, unmodeled
    /// `M0`, undefined SGPRs, and root pointers are refused by the caller's
    /// names, as for `s_load`'s `soffset`.
    pub(in crate::spirv::emit_stage) fn buffer_soffset_slot(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        soffset: &Operand,
        what: &'static str,
        undefined: &'static str,
        at: usize,
    ) -> Result<Option<u32>, ShaderError> {
        let code = match *soffset {
            Operand::Const(128) => return Ok(None),
            Operand::Const(code) => {
                let Some(bits) = crate::spirv::inline_int(code) else {
                    return Err(ShaderError::Unsupported { offset: at, what });
                };
                return Ok(Some(self.constant(Ty::U32, bits, at)?));
            }
            Operand::Scalar { code, .. } => code,
            _ => return Err(ShaderError::Unsupported { offset: at, what }),
        };
        if code == crate::gfx10::NULL {
            return Ok(None);
        }
        if is_exec_reg(Reg::S(code)) {
            return Err(ShaderError::Unsupported { offset: at, what });
        }
        let value = inst
            .read(Reg::S(code))
            .ok_or(ShaderError::Unsupported { offset: at, what })?;
        if self.ty(value) == Ty::Bool {
            return Err(ShaderError::Unsupported { offset: at, what });
        }
        if !defined.contains(&value) || self.scratch_undef_sgprs.contains(&value) {
            return Err(ShaderError::Unsupported {
                offset: at,
                what: if code == crate::ir::M0 {
                    what
                } else {
                    undefined
                },
            });
        }
        if let Some(class) = self.root_ptrs.get(&value) {
            return Err(ShaderError::Unsupported {
                offset: at,
                what: class.arithmetic(),
            });
        }
        let slot = self.slot(value, at)?;
        Ok(Some(self.coerce(writer, slot, self.ty(value), Ty::U32)))
    }

    /// Read a MUBUF VGPR address component (`vindex` or `voffset`), coerce
    /// float-typed bits to `u32`, and zero-extend to `u64`.
    pub(in crate::spirv::emit_stage) fn read_mubuf_vgpr64(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        reg: u8,
        at: usize,
    ) -> Result<u32, ShaderError> {
        let value = inst.read(Reg::V(reg)).ok_or(ShaderError::Unsupported {
            offset: at,
            what: "buffer address",
        })?;
        if !defined.contains(&value) {
            return Err(ShaderError::Unsupported {
                offset: at,
                what: "buffer address is not defined",
            });
        }
        if self.ty(value) == Ty::Bool {
            return Err(ShaderError::Unsupported {
                offset: at,
                what: "raw mask read",
            });
        }
        let lane = self.slot(value, at)?;
        // Address VGPRs are untyped dword bits: reinterpret an f32 value
        // before widening it to 64 bits.
        let lane = self.coerce(writer, lane, self.ty(value), Ty::U32);
        let lane64 = writer.id();
        writer.op(OP_U_CONVERT, &[self.u64_type, lane64, lane]);
        Ok(lane64)
    }

    /// The stride field of a buffer descriptor's second dword.
    fn buffer_stride(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        base: u8,
        at: usize,
    ) -> Result<u32, ShaderError> {
        let high_reg = base.checked_add(1).ok_or(ShaderError::Unsupported {
            offset: at,
            what: "buffer descriptor",
        })?;
        let high = self.read_scalar_u32(
            defined,
            inst,
            high_reg,
            at,
            "buffer descriptor",
            "buffer descriptor is not defined",
        )?;
        let shift = *self
            .u32_constants
            .get(&16)
            .ok_or(ShaderError::Unsupported {
                offset: at,
                what: "stride shift",
            })?;
        let mask = *self
            .u32_constants
            .get(&0x3FFF)
            .ok_or(ShaderError::Unsupported {
                offset: at,
                what: "stride mask",
            })?;
        let shifted = writer.id();
        writer.op(
            OP_SHIFT_RIGHT_LOGICAL,
            &[self.u32_type, shifted, high, shift],
        );
        let stride = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, stride, shifted, mask]);
        Ok(stride)
    }

    /// Address, masked base and stride of a buffer descriptor loaded through
    /// the scalar path: `base + aligned immediate`. The base is returned
    /// separately so the caller can reject a 64-bit `base + offset` wrap.
    pub(super) fn buffer_address(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        base: u8,
        immediate: i32,
        at: usize,
    ) -> Result<(u32, u32, u32), ShaderError> {
        let base_address = self.buffer_base(writer, defined, inst, base, 4, at)?;
        let address = self.immediate_address(writer, base_address, immediate, at)?;
        let stride = self.buffer_stride(writer, defined, inst, base, at)?;
        Ok((address, base_address, stride))
    }

    /// Address, masked base, stride, `vindex64`, `in_elem_off64` and
    /// `byte_off64` of a MUBUF access.
    ///
    /// Computes the effective byte offset in `u64`:
    /// - `vindex64 = if idxen { u64(vindex) } else { 0 }`
    /// - `voffset64 = if offen { u64(voffset) } else { 0 }`
    /// - `in_elem_off64 = voffset64 + u64(immediate)`
    /// - `byte_off64 = vindex64 * u64(stride) + in_elem_off64`
    /// - `address = base_address + (byte_off64 & !3)`
    ///
    /// Bounds checks use the raw `vindex64`, `in_elem_off64`, and `byte_off64`
    /// while the physical address ignores the two LSBs, matching the RDNA2 ISA.
    ///
    /// A real `soffset` (`soffset_slot`) joins the final address,
    /// dword-aligned for a dword access and exact for a byte access; the
    /// bounds terms above still exclude it (`mubuf_bounds` adds it back
    /// only where the ISA's raw-mode check does). The seventh result is
    /// the widened address component, the eighth the full widened
    /// register value that check reduces `num_records` by.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mubuf_address(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        base: u8,
        addr_reg: u8,
        idxen: bool,
        offen: bool,
        immediate: u16,
        align_bytes: u32,
        soffset_slot: Option<u32>,
        at: usize,
    ) -> Result<(u32, u32, u32, u32, u32, u32, Option<u32>, Option<u32>), ShaderError> {
        let base_address = self.buffer_base(writer, defined, inst, base, align_bytes, at)?;
        let stride = self.buffer_stride(writer, defined, inst, base, at)?;
        let zero64 = *self.u64_constants.get(&0).ok_or(ShaderError::Unsupported {
            offset: at,
            what: "buffer offset",
        })?;
        let vindex64 = if idxen {
            self.read_mubuf_vgpr64(writer, defined, inst, addr_reg, at)?
        } else {
            zero64
        };
        let voffset64 = if offen {
            let voff_reg = addr_reg
                .checked_add(u8::from(idxen))
                .ok_or(ShaderError::Unsupported {
                    offset: at,
                    what: "buffer address",
                })?;
            self.read_mubuf_vgpr64(writer, defined, inst, voff_reg, at)?
        } else {
            zero64
        };
        let imm64 =
            *self
                .u64_constants
                .get(&u64::from(immediate))
                .ok_or(ShaderError::Unsupported {
                    offset: at,
                    what: "buffer offset",
                })?;
        // For aligned accesses (2- or 4-byte), clear the MUBUF immediate's
        // ignored low bits before adding to `voffset` so low bits in both
        // cannot carry into the physical address. Byte-aligned accesses keep
        // the exact byte offset.
        let aligned_imm = match align_bytes {
            1 => immediate,
            2 => immediate & !1,
            _ => immediate & !3,
        };
        let aligned_imm64 =
            *self
                .u64_constants
                .get(&u64::from(aligned_imm))
                .ok_or(ShaderError::Unsupported {
                    offset: at,
                    what: "buffer offset",
                })?;
        let elem_off = if idxen {
            let stride64 = writer.id();
            writer.op(OP_U_CONVERT, &[self.u64_type, stride64, stride]);
            let off = writer.id();
            writer.op(OP_IMUL, &[self.u64_type, off, vindex64, stride64]);
            Some(off)
        } else {
            None
        };
        let combine_offset = |writer: &mut Writer, imm: u16, imm_id: u32| -> u32 {
            if offen {
                if imm != 0 {
                    let sum = writer.id();
                    writer.op(OP_IADD, &[self.u64_type, sum, voffset64, imm_id]);
                    sum
                } else {
                    voffset64
                }
            } else {
                imm_id
            }
        };
        let add_elem_off = |writer: &mut Writer, in_elem: u32| -> u32 {
            if let Some(off) = elem_off {
                let sum = writer.id();
                writer.op(OP_IADD, &[self.u64_type, sum, off, in_elem]);
                sum
            } else {
                in_elem
            }
        };
        let in_elem_off64 = combine_offset(writer, immediate, imm64);
        let byte_off64 = add_elem_off(writer, in_elem_off64);
        let addr_byte_off64 = if aligned_imm == immediate {
            byte_off64
        } else {
            let addr_in_elem_off64 = combine_offset(writer, aligned_imm, aligned_imm64);
            add_elem_off(writer, addr_in_elem_off64)
        };
        let effective_off64 = if align_bytes == 1 {
            addr_byte_off64
        } else {
            let mask_bits = if align_bytes == 2 {
                0xFFFF_FFFF_FFFF_FFFE
            } else {
                0xFFFF_FFFF_FFFF_FFFC
            };
            let align_mask64 =
                *self
                    .u64_constants
                    .get(&mask_bits)
                    .ok_or(ShaderError::Unsupported {
                        offset: at,
                        what: "buffer alignment",
                    })?;
            let aligned_off64 = writer.id();
            writer.op(
                OP_BITWISE_AND,
                &[self.u64_type, aligned_off64, addr_byte_off64, align_mask64],
            );
            aligned_off64
        };
        let address64 = writer.id();
        writer.op(
            OP_IADD,
            &[self.u64_type, address64, base_address, effective_off64],
        );
        let soffset64 = match soffset_slot {
            None => None,
            Some(slot) => {
                let offset = match align_bytes {
                    1 => slot,
                    2 => {
                        let mask = *self.u32_constants.get(&0xFFFF_FFFE).ok_or(
                            ShaderError::Unsupported {
                                offset: at,
                                what: "buffer soffset",
                            },
                        )?;
                        let masked = writer.id();
                        writer.op(OP_BITWISE_AND, &[self.u32_type, masked, slot, mask]);
                        masked
                    }
                    _ => {
                        let mask = *self.u32_constants.get(&0xFFFF_FFFC).ok_or(
                            ShaderError::Unsupported {
                                offset: at,
                                what: "buffer soffset",
                            },
                        )?;
                        let masked = writer.id();
                        writer.op(OP_BITWISE_AND, &[self.u32_type, masked, slot, mask]);
                        masked
                    }
                };
                let wide = writer.id();
                writer.op(OP_U_CONVERT, &[self.u64_type, wide, offset]);
                Some(wide)
            }
        };
        // The full register value, for the raw-mode reduced limit (the
        // note says "reduced by sgpr_offset", with no alignment masking).
        let soffset_full64 = match soffset_slot {
            None => None,
            Some(slot) => {
                let wide = writer.id();
                writer.op(OP_U_CONVERT, &[self.u64_type, wide, slot]);
                Some(wide)
            }
        };
        let address64 = match soffset64 {
            Some(wide) => {
                let sum = writer.id();
                writer.op(OP_IADD, &[self.u64_type, sum, address64, wide]);
                sum
            }
            None => address64,
        };
        Ok((
            address64,
            base_address,
            stride,
            vindex64,
            in_elem_off64,
            byte_off64,
            soffset64,
            soffset_full64,
        ))
    }

    /// Align a 48-bit sign-extended runtime-format buffer base address by
    /// `eff_align` (`1`, `2`, or `4`) using only compile-time constant
    /// alignment masks (`!1u64`, `!3u64`) and `OpSelect` so address-provenance
    /// analyses preserve root tracking across the alignment.
    pub(in crate::spirv::emit_stage) fn align_runtime_buffer_base(
        &self,
        writer: &mut Writer,
        raw_base: u32,
        eff_align: u32,
        at: usize,
    ) -> Result<u32, ShaderError> {
        let u64_k = |bits: u64| {
            self.u64_constants
                .get(&bits)
                .copied()
                .ok_or(ShaderError::Unsupported {
                    offset: at,
                    what: "buffer alignment",
                })
        };
        let mask2 = u64_k(0xFFFF_FFFF_FFFF_FFFE)?;
        let mask4 = u64_k(0xFFFF_FFFF_FFFF_FFFC)?;
        let base_align2 = writer.id();
        writer.op(
            OP_BITWISE_AND,
            &[self.u64_type, base_align2, raw_base, mask2],
        );
        let base_align4 = writer.id();
        writer.op(
            OP_BITWISE_AND,
            &[self.u64_type, base_align4, raw_base, mask4],
        );
        let is_align1 = self.compare(writer, OP_I_EQUAL, eff_align, self.one);
        let two = self.constant(Ty::U32, 2, at)?;
        let is_align2 = self.compare(writer, OP_I_EQUAL, eff_align, two);
        let base_2_or_4 = self.select(writer, self.u64_type, is_align2, base_align2, base_align4);
        Ok(self.select(writer, self.u64_type, is_align1, raw_base, base_2_or_4))
    }

    /// Address and bounds terms for a runtime-format `buffer_*_format_*`
    /// instruction (RDNA2 §8.1.5, §8.1.7): supports runtime component alignment
    /// (`eff_align`: `1` for 1B-aligned/subword, `2` for 2B-aligned, `4` for
    /// 4B-aligned), `ADD_TID_ENABLE` (`word3[23]` when `use_add_tid` holds
    /// in Compute/Mesh), and swizzled addressing (`word1[31]`, `word3[22:21]`,
    /// `element_size = 4`).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::spirv::emit_stage) fn runtime_buffer_address(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        base: u8,
        addr_reg: u8,
        idxen: bool,
        offen: bool,
        immediate: u16,
        word3: u32,
        eff_align: u32,
        use_add_tid: bool,
        soffset_slot: Option<u32>,
        at: usize,
    ) -> Result<(u32, u32, u32, u32, u32, u32, Option<u32>), ShaderError> {
        let u64_k = |bits: u64| {
            self.u64_constants
                .get(&bits)
                .copied()
                .ok_or(ShaderError::Unsupported {
                    offset: at,
                    what: "buffer offset",
                })
        };
        let zero64 = u64_k(0)?;
        let eff_align64 = writer.id();
        writer.op(OP_U_CONVERT, &[self.u64_type, eff_align64, eff_align]);
        let align_mask64 = writer.id();
        writer.op(
            OP_I_SUB,
            &[self.u64_type, align_mask64, zero64, eff_align64],
        );

        let low = self.read_scalar_u32(
            defined,
            inst,
            base,
            at,
            "address component",
            "address component is not defined",
        )?;
        let high_reg = base.checked_add(1).ok_or(ShaderError::Unsupported {
            offset: at,
            what: "address component",
        })?;
        let high_raw = self.read_scalar_u32(
            defined,
            inst,
            high_reg,
            at,
            "address component",
            "address component is not defined",
        )?;
        let high = self.mask_dword(writer, high_raw, 0xFFFF, at)?;
        let raw_base = self.pack_u64(writer, low, high);
        let raw_base = self.sign_extend_48bit(writer, raw_base, at)?;
        let base_address = self.align_runtime_buffer_base(writer, raw_base, eff_align, at)?;

        let shift16 = self.constant(Ty::U32, 16, at)?;
        let mask_stride = self.constant(Ty::U32, 0x3FFF, at)?;
        let shifted = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, high_raw, shift16);
        let stride = self.binary(writer, OP_BITWISE_AND, shifted, mask_stride);
        let stride64 = writer.id();
        writer.op(OP_U_CONVERT, &[self.u64_type, stride64, stride]);

        let swiz_shift = self.constant(Ty::U32, 31, at)?;
        let swiz_bit = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, high_raw, swiz_shift);
        let swizzle_en = self.compare(writer, OP_I_NOT_EQUAL, swiz_bit, self.zero);

        let raw_vindex64 = if idxen {
            self.read_mubuf_vgpr64(writer, defined, inst, addr_reg, at)?
        } else {
            zero64
        };
        let vindex64 = if use_add_tid {
            let add_tid_shift = self.constant(Ty::U32, 23, at)?;
            let add_tid_shifted = self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, word3, add_tid_shift);
            let add_tid_bit = self.binary(writer, OP_BITWISE_AND, add_tid_shifted, self.one);
            let add_tid = self.compare(writer, OP_I_NOT_EQUAL, add_tid_bit, self.zero);
            let lane_var = self.subgroup_lane.ok_or(ShaderError::Unsupported {
                offset: at,
                what: "lane id",
            })?;
            let raw_lane = writer.id();
            writer.op(OP_LOAD, &[self.u32_type, raw_lane, lane_var]);
            let lane_mask =
                self.constant(Ty::U32, if self.program.wave64 { 63 } else { 31 }, at)?;
            let lane_id = self.binary(writer, OP_BITWISE_AND, raw_lane, lane_mask);
            let lane_id64 = writer.id();
            writer.op(OP_U_CONVERT, &[self.u64_type, lane_id64, lane_id]);
            let tid_vindex64 = writer.id();
            writer.op(
                OP_IADD,
                &[self.u64_type, tid_vindex64, raw_vindex64, lane_id64],
            );
            self.select(writer, self.u64_type, add_tid, tid_vindex64, raw_vindex64)
        } else {
            raw_vindex64
        };

        let voffset64 = if offen {
            let voff_reg = addr_reg
                .checked_add(u8::from(idxen))
                .ok_or(ShaderError::Unsupported {
                    offset: at,
                    what: "buffer address",
                })?;
            self.read_mubuf_vgpr64(writer, defined, inst, voff_reg, at)?
        } else {
            zero64
        };
        let imm64 = u64_k(u64::from(immediate))?;
        let addr_imm64 = writer.id();
        writer.op(
            OP_BITWISE_AND,
            &[self.u64_type, addr_imm64, imm64, align_mask64],
        );
        let combine_offset = |writer: &mut Writer, imm_id: u32| -> u32 {
            if offen {
                if immediate != 0 {
                    let sum = writer.id();
                    writer.op(OP_IADD, &[self.u64_type, sum, voffset64, imm_id]);
                    sum
                } else {
                    voffset64
                }
            } else {
                imm_id
            }
        };
        let in_elem_off64 = combine_offset(writer, imm64);
        let addr_in_elem_off64 = combine_offset(writer, addr_imm64);

        // Swizzled addressing (§8.1.5): element_size = 4, index_stride = 8 << word3[22:21].
        let byte_off_helper = self
            .mubuf_byte_off
            .ok_or(ShaderError::Malformed("mubuf byte offset helper missing"))?;
        let compute_offset = |writer: &mut Writer, in_elem: u32| -> u32 {
            let res = writer.id();
            writer.op(
                OP_FUNCTION_CALL,
                &[
                    self.u64_type,
                    res,
                    byte_off_helper,
                    word3,
                    stride64,
                    vindex64,
                    in_elem,
                    swizzle_en,
                ],
            );
            res
        };

        let byte_off64 = compute_offset(writer, in_elem_off64);
        let addr_byte_off64 = compute_offset(writer, addr_in_elem_off64);
        let effective_off64 = writer.id();
        writer.op(
            OP_BITWISE_AND,
            &[self.u64_type, effective_off64, addr_byte_off64, align_mask64],
        );
        let mut address64 = writer.id();
        writer.op(
            OP_IADD,
            &[self.u64_type, address64, base_address, effective_off64],
        );

        let soffset_full64 = match soffset_slot {
            None => None,
            Some(slot) => {
                let raw_soff64 = writer.id();
                writer.op(OP_U_CONVERT, &[self.u64_type, raw_soff64, slot]);
                let eff_soff64 = writer.id();
                writer.op(
                    OP_BITWISE_AND,
                    &[self.u64_type, eff_soff64, raw_soff64, align_mask64],
                );
                let sum = writer.id();
                writer.op(OP_IADD, &[self.u64_type, sum, address64, eff_soff64]);
                address64 = sum;
                Some(raw_soff64)
            }
        };

        Ok((
            address64,
            base_address,
            stride,
            vindex64,
            in_elem_off64,
            byte_off64,
            soffset_full64,
        ))
    }
}
