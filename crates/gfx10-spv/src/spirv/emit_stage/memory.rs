//! The memory instruction arms: `s_load_dwordx*`, `s_buffer_load_dword*`,
//! the MUBUF raw/structured forms and the `global_*` dword forms, plus the
//! address helpers they share.
use super::*;

impl StageEmit<'_> {
    pub(super) fn pack_u64(&self, writer: &mut Writer, low: u32, high: u32) -> u32 {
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

    pub(super) fn mask_dword(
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

    /// 64-bit address of a global access: `saddr pair + vaddr + offset`.
    ///
    /// `high_mask` is applied to the pair's high dword before it becomes the
    /// address's upper half. A V# packs its high 16 address bits in the low
    /// half of the second dword and its stride above them, so a buffer
    /// descriptor passes `Some(0xFFFF)`; a plain 64-bit address passes `None`.
    /// `low_mask` is applied to the low dword first: SMEM and every V# ignore
    /// the low two bits of every address component for a dword access, so
    /// those paths pass `Some(!3)`.
    #[allow(clippy::too_many_arguments)]
    fn global_address(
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
    ) -> Result<u32, ShaderError> {
        const OP_IADD: u32 = 128;
        const OP_U_CONVERT: u32 = 113;

        let read = |writer: &mut Writer, reg: Reg| -> Result<u32, ShaderError> {
            let value = inst.read(reg).ok_or(ShaderError::Unsupported {
                offset: at,
                what: "address component",
            })?;
            if !defined.contains(&value) {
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
        let mut address = if saddr == crate::gfx10::NULL {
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
            let high = read(writer, Reg::V(*reg + 1))?;
            self.pack_u64(writer, low, high)
        } else {
            let low = read(writer, Reg::S(saddr))?;
            let low = match low_mask {
                Some(bits) => self.mask_dword(writer, low, bits, at)?,
                None => low,
            };
            let high = read(writer, Reg::S(saddr + 1))?;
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
            address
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
        Ok(address)
    }

    /// Address of an SMEM access: `base pair + immediate + soffset`. The
    /// immediate is a signed byte offset; its low two bits are ignored, as
    /// the dword-aligned S_LOAD ignores them, and it is sign-extended to 64
    /// bits so a negative one borrows with the address. The register offset
    /// is added.
    fn smem_address(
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
        let address = if let Some(PtrClass::Table(member_index)) = base_class {
            let hi_val = inst
                .read(Reg::S(base + 1))
                .ok_or(ShaderError::Unsupported {
                    offset: at,
                    what: "address component",
                })?;
            if !defined.contains(&hi_val) {
                return Err(ShaderError::Unsupported {
                    offset: at,
                    what: "address component is not defined",
                });
            }
            let hi_is_pc_zero = matches!(
                self.pc_rel.get(hi_val),
                Some(crate::spirv::pc_rel::PcVal::PcHi {
                    exact_hi: Some(0),
                    vsharp_flags: false,
                })
            );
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
        } else {
            if let Some(class) = inst
                .read(Reg::S(base + 1))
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
        if !defined.contains(&value) {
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
    fn sign_extend_48bit(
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
        byte_addressed: bool,
        at: usize,
    ) -> Result<u32, ShaderError> {
        self.global_address(
            writer,
            defined,
            inst,
            base,
            None,
            0,
            at,
            Some(0xFFFF),
            (!byte_addressed).then_some(0xFFFF_FFFC),
        )
    }

    /// Read an SGPR dword as a `u32` slot, verifying it is defined and not a
    /// boolean lane mask.
    pub(super) fn read_scalar_u32(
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
        if !defined.contains(&value) {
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
    pub(super) fn buffer_soffset_slot(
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
        if !defined.contains(&value) {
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
    pub(super) fn read_mubuf_vgpr64(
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
        let high = self.read_scalar_u32(
            defined,
            inst,
            base + 1,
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
    fn buffer_address(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        base: u8,
        immediate: i32,
        at: usize,
    ) -> Result<(u32, u32, u32), ShaderError> {
        let base_address = self.buffer_base(writer, defined, inst, base, false, at)?;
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
    fn mubuf_address(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        base: u8,
        addr_reg: u8,
        idxen: bool,
        offen: bool,
        immediate: u16,
        byte_addressed: bool,
        soffset_slot: Option<u32>,
        at: usize,
    ) -> Result<(u32, u32, u32, u32, u32, u32, Option<u32>, Option<u32>), ShaderError> {
        let base_address = self.buffer_base(writer, defined, inst, base, byte_addressed, at)?;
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
            self.read_mubuf_vgpr64(writer, defined, inst, addr_reg + u8::from(idxen), at)?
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
        // For dword accesses, clear the MUBUF immediate's ignored low two bits
        // before adding to `voffset` so low bits in both cannot carry into the
        // physical address. Byte/short accesses keep the exact byte offset.
        let aligned_imm = if byte_addressed {
            immediate
        } else {
            immediate & !3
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
        let align_mask64 =
            *self
                .u64_constants
                .get(&0xFFFF_FFFF_FFFF_FFFC)
                .ok_or(ShaderError::Unsupported {
                    offset: at,
                    what: "buffer alignment",
                })?;
        let effective_off64 = if byte_addressed {
            addr_byte_off64
        } else {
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
                let offset =
                    if byte_addressed {
                        slot
                    } else {
                        let mask = *self.u32_constants.get(&0xFFFF_FFFC).ok_or(
                            ShaderError::Unsupported {
                                offset: at,
                                what: "buffer soffset",
                            },
                        )?;
                        let masked = writer.id();
                        writer.op(OP_BITWISE_AND, &[self.u32_type, masked, slot, mask]);
                        masked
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

    /// Address and bounds terms for a runtime-format `buffer_*_format_*`
    /// instruction (RDNA2 §8.1.5): supports runtime `is_subword` (`bytes < 4`),
    /// `ADD_TID_ENABLE` (`word3[23]` when `use_add_tid` holds in Compute/Mesh),
    /// and swizzled addressing (`word1[31]`, `word3[22:21]`, `element_size = 4`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn runtime_buffer_address(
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
        is_subword: u32,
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
        let one64 = u64_k(1)?;
        let two64 = u64_k(2)?;
        let three64 = u64_k(3)?;
        let align_mask64 = u64_k(0xFFFF_FFFF_FFFF_FFFC)?;

        let low = self.read_scalar_u32(
            defined,
            inst,
            base,
            at,
            "address component",
            "address component is not defined",
        )?;
        let high_raw = self.read_scalar_u32(
            defined,
            inst,
            base + 1,
            at,
            "address component",
            "address component is not defined",
        )?;
        let high = self.mask_dword(writer, high_raw, 0xFFFF, at)?;
        let raw_base = self.pack_u64(writer, low, high);
        let raw_base = self.sign_extend_48bit(writer, raw_base, at)?;
        let aligned_base = writer.id();
        writer.op(
            OP_BITWISE_AND,
            &[self.u64_type, aligned_base, raw_base, align_mask64],
        );
        let base_address = self.select(writer, self.u64_type, is_subword, raw_base, aligned_base);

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
            self.read_mubuf_vgpr64(writer, defined, inst, addr_reg + u8::from(idxen), at)?
        } else {
            zero64
        };
        let imm64 = u64_k(u64::from(immediate))?;
        let aligned_imm = immediate & !3;
        let aligned_imm64 = u64_k(u64::from(aligned_imm))?;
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
        let in_elem_off64 = combine_offset(writer, immediate, imm64);
        let addr_in_elem_off64 = if aligned_imm == immediate {
            in_elem_off64
        } else {
            combine_offset(writer, aligned_imm, aligned_imm64)
        };

        // Swizzled addressing (§8.1.5): element_size = 4, index_stride = 8 << word3[22:21].
        let idx_stride_shift_amt = self.constant(Ty::U32, 21, at)?;
        let three32 = self.constant(Ty::U32, 3, at)?;
        let idx_stride_raw =
            self.binary(writer, OP_SHIFT_RIGHT_LOGICAL, word3, idx_stride_shift_amt);
        let idx_stride_code = self.binary(writer, OP_BITWISE_AND, idx_stride_raw, three32);
        let idx_stride_shift32 = self.binary(writer, OP_IADD, idx_stride_code, three32);
        let idx_stride_shift64 = writer.id();
        writer.op(
            OP_U_CONVERT,
            &[self.u64_type, idx_stride_shift64, idx_stride_shift32],
        );
        let idx_stride64 = writer.id();
        writer.op(
            OP_SHIFT_LEFT_LOGICAL,
            &[self.u64_type, idx_stride64, one64, idx_stride_shift64],
        );
        let idx_stride_mask64 = writer.id();
        writer.op(
            OP_I_SUB,
            &[self.u64_type, idx_stride_mask64, idx_stride64, one64],
        );
        let index_msb = writer.id();
        writer.op(
            OP_SHIFT_RIGHT_LOGICAL,
            &[self.u64_type, index_msb, vindex64, idx_stride_shift64],
        );
        let index_lsb = writer.id();
        writer.op(
            OP_BITWISE_AND,
            &[self.u64_type, index_lsb, vindex64, idx_stride_mask64],
        );
        let index_lsb_bytes = writer.id();
        writer.op(
            OP_SHIFT_LEFT_LOGICAL,
            &[self.u64_type, index_lsb_bytes, index_lsb, two64],
        );
        let index_msb_stride = writer.id();
        writer.op(
            OP_IMUL,
            &[self.u64_type, index_msb_stride, index_msb, stride64],
        );
        let elem_off = if idxen {
            let off = writer.id();
            writer.op(OP_IMUL, &[self.u64_type, off, vindex64, stride64]);
            Some(off)
        } else {
            None
        };
        let compute_offset = |writer: &mut Writer, in_elem: u32| -> u32 {
            let linear = if let Some(off) = elem_off {
                let sum = writer.id();
                writer.op(OP_IADD, &[self.u64_type, sum, off, in_elem]);
                sum
            } else {
                // Even without idxen, ADD_TID_ENABLE can make vindex64 non-zero.
                let off = writer.id();
                writer.op(OP_IMUL, &[self.u64_type, off, vindex64, stride64]);
                let sum = writer.id();
                writer.op(OP_IADD, &[self.u64_type, sum, off, in_elem]);
                sum
            };
            let off_msb = writer.id();
            writer.op(
                OP_SHIFT_RIGHT_LOGICAL,
                &[self.u64_type, off_msb, in_elem, two64],
            );
            let off_msb_bytes = writer.id();
            writer.op(
                OP_SHIFT_LEFT_LOGICAL,
                &[self.u64_type, off_msb_bytes, off_msb, two64],
            );
            let off_lsb = writer.id();
            writer.op(OP_BITWISE_AND, &[self.u64_type, off_lsb, in_elem, three64]);
            let tile_row = writer.id();
            writer.op(
                OP_IADD,
                &[self.u64_type, tile_row, index_msb_stride, off_msb_bytes],
            );
            let outer = writer.id();
            writer.op(
                OP_SHIFT_LEFT_LOGICAL,
                &[self.u64_type, outer, tile_row, idx_stride_shift64],
            );
            let inner = writer.id();
            writer.op(OP_IADD, &[self.u64_type, inner, index_lsb_bytes, off_lsb]);
            let swizzled = writer.id();
            writer.op(OP_IADD, &[self.u64_type, swizzled, outer, inner]);
            self.select(writer, self.u64_type, swizzle_en, swizzled, linear)
        };

        let byte_off64 = compute_offset(writer, in_elem_off64);
        let addr_byte_off64 = if aligned_imm == immediate {
            byte_off64
        } else {
            compute_offset(writer, addr_in_elem_off64)
        };
        let dword_off64 = writer.id();
        writer.op(
            OP_BITWISE_AND,
            &[self.u64_type, dword_off64, addr_byte_off64, align_mask64],
        );
        let effective_off64 =
            self.select(writer, self.u64_type, is_subword, byte_off64, dword_off64);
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
                let align_mask32 = self.constant(Ty::U32, 0xFFFF_FFFC, at)?;
                let aligned_slot = self.binary(writer, OP_BITWISE_AND, slot, align_mask32);
                let aligned_soff64 = writer.id();
                writer.op(OP_U_CONVERT, &[self.u64_type, aligned_soff64, aligned_slot]);
                let eff_soff64 = self.select(
                    writer,
                    self.u64_type,
                    is_subword,
                    raw_soff64,
                    aligned_soff64,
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

    pub(super) fn smem_load(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        // Loaded dwords in EXEC are a raw wave mask, like an
        // integer moved there.
        if inst.writes.iter().any(|&(reg, _)| is_exec_reg(reg)) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask write",
            });
        }
        let Fields::Smem {
            base,
            offset: smem,
            soffset,
            ..
        } = &inst.fields
        else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let Operand::Scalar { code: base, .. } = base else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "smem base",
            });
        };
        let dwords = match name {
            "s_load_dword" => 1,
            "s_load_dwordx2" => 2,
            "s_load_dwordx4" => 4,
            "s_load_dwordx8" => 8,
            _ => 16,
        };
        if inst.writes.len() != dwords {
            return Err(ShaderError::Unsupported {
                offset,
                what: "smem write count",
            });
        }
        // The ISA aligns x2 destinations to 2 SGPRs and x4/x8/x16 to 4 SGPRs.
        let Some(Reg::S(dest)) = inst.writes.first().map(|(reg, _)| *reg) else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "smem destination",
            });
        };
        if u32::from(dest) % (dwords as u32).min(4) != 0 {
            return Err(ShaderError::Unsupported {
                offset,
                what: "smem alignment",
            });
        }
        if let Some(&PtrClass::Heap(member_index)) = inst
            .read(Reg::S(*base))
            .and_then(|value| self.root_ptrs.get(&value))
        {
            return self.smem_heap_load(
                writer,
                defined,
                inst,
                member_index,
                *base,
                soffset,
                *smem,
                dwords,
                offset,
            );
        }
        let table_with_pc_zero_hi = matches!(
            inst.read(Reg::S(*base))
                .and_then(|v| self.root_ptrs.get(&v)),
            Some(PtrClass::Table(_))
        ) && matches!(
            inst.read(Reg::S(*base + 1))
                .and_then(|v| self.pc_rel.get(v)),
            Some(crate::spirv::pc_rel::PcVal::PcHi {
                exact_hi: Some(0),
                vsharp_flags: false,
            })
        );
        if !table_with_pc_zero_hi && self.pc_rel.is_pc_smem_base(inst, *base) {
            return self
                .smem_pc_rel_load(writer, defined, inst, *base, soffset, *smem, dwords, offset);
        }
        let mut address =
            self.smem_address(writer, defined, inst, *base, soffset, *smem, offset)?;
        let four = *self.u32_constants.get(&4).ok_or(ShaderError::Unsupported {
            offset,
            what: "four",
        })?;
        let four64 = writer.id();
        writer.op(OP_U_CONVERT, &[self.u64_type, four64, four]);
        for i in 0..dwords {
            let pointer = writer.id();
            writer.op(OP_CONVERT_U_TO_PTR, &[self.value_pointer, pointer, address]);
            let loaded = writer.id();
            writer.op(OP_LOAD, &[self.u32_type, loaded, pointer, 2, 4]);
            let (_, value) = inst.writes[i];
            let dst = self.slot(value, offset)?;
            writer.op(OP_COPY_OBJECT, &[self.u32_type, dst, loaded]);
            defined.insert(value);
            // Every dword is its own load, so each destination is a
            // distinct SSA value and a later read picks the right one.
            if i + 1 < dwords {
                let next = writer.id();
                writer.op(OP_IADD, &[self.u64_type, next, address, four64]);
                address = next;
            }
        }
        Ok(())
    }

    pub(super) fn smem_buffer_load(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        // Loaded dwords in EXEC are a raw wave mask, like an
        // integer moved there.
        if inst.writes.iter().any(|&(reg, _)| is_exec_reg(reg)) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask write",
            });
        }
        let Fields::Smem {
            base,
            offset: smem,
            soffset,
            ..
        } = &inst.fields
        else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let Operand::Scalar { code: base, .. } = base else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "smem base",
            });
        };
        // A real soffset is an unsigned byte offset: section 7.2.1 defines
        // the checked offset as "offset = OFFSET + SOFFSET", so the
        // per-dword check below uses imm + (soffset & !3) + 4i (a negative
        // immediate stays out of bounds whatever the soffset), and the
        // register joins the aligned address.
        let soffset_slot = self.buffer_soffset_slot(
            writer,
            defined,
            inst,
            soffset,
            "smem soffset",
            "smem soffset is not defined",
            offset,
        )?;
        let dwords = buffer_load_dwords(name);
        if inst.writes.len() != dwords as usize {
            return Err(ShaderError::Unsupported {
                offset,
                what: "smem write count",
            });
        }
        // The ISA aligns x2 destinations to 2 SGPRs and x4/x8/x16 to 4 SGPRs.
        let Some(Reg::S(dest)) = inst.writes.first().map(|(reg, _)| *reg) else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "smem destination",
            });
        };
        if u32::from(dest) % dwords.min(4) != 0 {
            return Err(ShaderError::Unsupported {
                offset,
                what: "smem alignment",
            });
        }
        let (address, base_address, stride) =
            self.buffer_address(writer, defined, inst, *base, *smem, offset)?;
        let soffset64 = match soffset_slot {
            None => None,
            Some(slot) => {
                let mask =
                    *self
                        .u32_constants
                        .get(&0xFFFF_FFFC)
                        .ok_or(ShaderError::Unsupported {
                            offset,
                            what: "smem soffset",
                        })?;
                let aligned = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, aligned, slot, mask]);
                let wide = writer.id();
                writer.op(OP_U_CONVERT, &[self.u64_type, wide, aligned]);
                Some(wide)
            }
        };
        let address = match soffset64 {
            Some(wide) => {
                let sum = writer.id();
                writer.op(OP_IADD, &[self.u64_type, sum, address, wide]);
                sum
            }
            None => address,
        };
        // The third descriptor dword is NUM_RECORDS. For stride == 0 it is
        // the byte bound; for stride > 0 (structured) the byte bound is
        // u64(num_records) * u64(stride).
        let size = self.read_scalar_u32(
            defined,
            inst,
            *base + 2,
            offset,
            "buffer size",
            "buffer size is not defined",
        )?;
        let num_records64 = writer.id();
        writer.op(OP_U_CONVERT, &[self.u64_type, num_records64, size]);
        let stride64 = writer.id();
        writer.op(OP_U_CONVERT, &[self.u64_type, stride64, stride]);
        let structured_limit = writer.id();
        writer.op(
            OP_IMUL,
            &[self.u64_type, structured_limit, num_records64, stride64],
        );
        let constant_buffer = writer.id();
        writer.op(
            OP_I_EQUAL,
            &[self.bool_type, constant_buffer, stride, self.zero],
        );
        let byte_limit = writer.id();
        writer.op(
            OP_SELECT,
            &[
                self.u64_type,
                byte_limit,
                constant_buffer,
                num_records64,
                structured_limit,
            ],
        );
        if self.pc_rel.is_pc_smem_base(inst, *base) {
            return self.smem_pc_rel_buffer_load(
                writer,
                defined,
                inst,
                *base,
                *smem,
                soffset64,
                address,
                base_address,
                byte_limit,
                dwords,
                offset,
            );
        }
        let function = self.buffer_load.ok_or(ShaderError::Unsupported {
            offset,
            what: "buffer load helper",
        })?;
        let address_limit =
            *self
                .u64_constants
                .get(&VSHARP_HALF_LIMIT)
                .ok_or(ShaderError::Unsupported {
                    offset,
                    what: "buffer address limit",
                })?;
        // The ISA ignores the immediate's low two bits for the
        // address but checks each dword's raw byte offset against the
        // byte limit. A size that is not a multiple of 4 therefore
        // makes an unaligned offset at or past the size out of bounds
        // even though its aligned address is below the size. With a real
        // soffset the checked offset is imm + (soffset & !3) + 4i
        // (section 7.2.1); a negative immediate keeps its out-of-bounds
        // sign-extended offset and never gains the soffset.
        let mut address = address;
        let four = *self.u32_constants.get(&4).ok_or(ShaderError::Unsupported {
            offset,
            what: "four",
        })?;
        let four64 = writer.id();
        writer.op(OP_U_CONVERT, &[self.u64_type, four64, four]);
        for i in 0..dwords {
            let at = s_buffer_dword_offset(*smem, i);
            let at = *self
                .u64_constants
                .get(&at)
                .ok_or(ShaderError::Unsupported {
                    offset,
                    what: "buffer offset",
                })?;
            let at = match soffset64 {
                Some(wide) if *smem >= 0 => {
                    let sum = writer.id();
                    writer.op(OP_IADD, &[self.u64_type, sum, at, wide]);
                    sum
                }
                _ => at,
            };
            let loaded = writer.id();
            writer.op(
                OP_FUNCTION_CALL,
                &[
                    self.u32_type,
                    loaded,
                    function,
                    address,
                    at,
                    byte_limit,
                    base_address,
                    address_limit,
                ],
            );
            let (_, value) = inst.writes[i as usize];
            let dst = self.slot(value, offset)?;
            writer.op(OP_COPY_OBJECT, &[self.u32_type, dst, loaded]);
            defined.insert(value);
            if i + 1 < dwords {
                let next = writer.id();
                writer.op(OP_IADD, &[self.u64_type, next, address, four64]);
                address = next;
            }
        }
        Ok(())
    }

    pub(super) fn read_vdata_u32(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        reg: u8,
        allow_bool: bool,
        what: &'static str,
        at: usize,
    ) -> Result<u32, ShaderError> {
        let value = inst
            .read(Reg::V(reg))
            .ok_or(ShaderError::Unsupported { offset: at, what })?;
        if !defined.contains(&value) {
            return Err(ShaderError::Unsupported {
                offset: at,
                what: match what {
                    "atomic data" => "atomic data is not defined",
                    _ => "store value is not defined",
                },
            });
        }
        let ty = self.ty(value);
        if ty == Ty::Bool && !allow_bool {
            return Err(ShaderError::Unsupported {
                offset: at,
                what: "raw mask read",
            });
        }
        let slot = self.slot(value, at)?;
        Ok(if ty == Ty::F32 {
            self.coerce(writer, slot, Ty::F32, Ty::U32)
        } else if ty == Ty::Bool {
            self.coerce(writer, slot, Ty::Bool, Ty::U32)
        } else {
            slot
        })
    }

    pub(super) fn split_phys_byte_address(
        &self,
        writer: &mut Writer,
        address64: u32,
        at: usize,
    ) -> Result<(u32, u32), ShaderError> {
        let align_mask64 =
            *self
                .u64_constants
                .get(&0xFFFF_FFFF_FFFF_FFFC)
                .ok_or(ShaderError::Unsupported {
                    offset: at,
                    what: "buffer alignment",
                })?;
        let three64 = *self.u64_constants.get(&3).ok_or(ShaderError::Unsupported {
            offset: at,
            what: "buffer alignment",
        })?;
        let word0 = writer.id();
        writer.op(
            OP_BITWISE_AND,
            &[self.u64_type, word0, address64, align_mask64],
        );
        let low64 = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u64_type, low64, address64, three64]);
        let byte_in_word = writer.id();
        writer.op(OP_U_CONVERT, &[self.u32_type, byte_in_word, low64]);
        Ok((word0, byte_in_word))
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_phys_subword_load(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        value: Value,
        address64: u32,
        kind: SubwordKind,
        allowed: u32,
        at: usize,
    ) -> Result<(), ShaderError> {
        let function = self.phys_subword_loads[kind.index()].ok_or(ShaderError::Unsupported {
            offset: at,
            what: "subword load helper",
        })?;
        let (word0_addr, byte_in_word) = self.split_phys_byte_address(writer, address64, at)?;
        let dst = self.slot(value, at)?;
        let target = if self.uses_exec { writer.id() } else { dst };
        writer.op(
            OP_FUNCTION_CALL,
            &[
                self.u32_type,
                target,
                function,
                word0_addr,
                byte_in_word,
                allowed,
            ],
        );
        self.finish_vector_pc_safe(writer, defined, inst, value, target, Ty::U32)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_phys_subword_store(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        data_reg: u8,
        address64: u32,
        is_16bit: bool,
        allowed: u32,
        at: usize,
    ) -> Result<(), ShaderError> {
        let function =
            self.phys_subword_stores[usize::from(is_16bit)].ok_or(ShaderError::Unsupported {
                offset: at,
                what: "subword store helper",
            })?;
        let stored =
            self.read_vdata_u32(writer, defined, inst, data_reg, false, "store value", at)?;
        let (word0_addr, byte_in_word) = self.split_phys_byte_address(writer, address64, at)?;
        let out = writer.id();
        writer.op(
            OP_FUNCTION_CALL,
            &[
                self.void_type,
                out,
                function,
                word0_addr,
                byte_in_word,
                stored,
                allowed,
            ],
        );
        Ok(())
    }

    /// Write a masked vector destination using an explicit `exec_guard` when
    /// provided (for returning atomics under WQM, selecting on `guard = EXEC & exact`
    /// rather than `EXEC` or `allowed` so active-OOB still yields `0` and
    /// exact-off WQM lanes preserve `old_dst`).
    pub(super) fn finish_vector_masked(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        value: Value,
        new_id: u32,
        ty: Ty,
        exec_guard: Option<u32>,
    ) -> Result<(), ShaderError> {
        let Some(mask_id) = exec_guard else {
            return self.finish_vector_pc_safe(writer, defined, inst, value, new_id, ty);
        };
        defined.insert(value);
        if !self.uses_exec {
            return Ok(());
        }
        let offset = inst.machine.offset;
        let Some(&(reg, _)) = inst
            .writes
            .iter()
            .find(|(reg, written)| matches!(reg, Reg::V(_)) && *written == value)
        else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "vector write",
            });
        };
        let dst = self.slot(value, offset)?;
        let old_id = if let Reg::V(r) = reg
            && self.pc_rel.is_dead_pc_old_dst(self.current_site.get(), r)
        {
            self.coerce(writer, self.zero, Ty::U32, ty)
        } else {
            let old = inst.read(reg).ok_or(ShaderError::Unsupported {
                offset,
                what: "old value",
            })?;
            if !defined.contains(&old)
                || (self.helper_lane_policy == HelperLanePolicy::Approximate
                    && self.pc_rel.is_pc(old))
            {
                if self.helper_lane_policy == HelperLanePolicy::Approximate
                    && self.pc_rel.is_pc(old)
                {
                    self.coerce(writer, self.zero, Ty::U32, ty)
                } else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "old value is not defined",
                    });
                }
            } else {
                self.coerce(writer, self.slot(old, offset)?, self.ty(old), ty)
            }
        };
        writer.op(OP_SELECT, &[self.type_id(ty), dst, mask_id, new_id, old_id]);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_phys_atomic(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        spec: PhysAtomicSpec,
        address64: u32,
        data_reg: u8,
        ret_value: Option<Value>,
        exec_guard: Option<u32>,
        allowed: u32,
        at: usize,
    ) -> Result<(), ShaderError> {
        let &(function, _) = self
            .phys_atomic_fns
            .get(&spec)
            .ok_or(ShaderError::Unsupported {
                offset: at,
                what: "atomic helper",
            })?;
        let src_val =
            self.read_vdata_u32(writer, defined, inst, data_reg, false, "atomic data", at)?;
        let cmp_val = if spec.compare_exchange {
            Some(self.read_vdata_u32(
                writer,
                defined,
                inst,
                data_reg + 1,
                false,
                "atomic comparator",
                at,
            )?)
        } else {
            None
        };
        let target = match ret_value {
            Some(value) if !self.uses_exec => self.slot(value, at)?,
            _ => writer.id(),
        };
        if let Some(cmp) = cmp_val {
            writer.op(
                OP_FUNCTION_CALL,
                &[
                    self.u32_type,
                    target,
                    function,
                    address64,
                    src_val,
                    cmp,
                    allowed,
                ],
            );
        } else {
            writer.op(
                OP_FUNCTION_CALL,
                &[self.u32_type, target, function, address64, src_val, allowed],
            );
        }
        if let Some(value) = ret_value {
            self.finish_vector_masked(writer, defined, inst, value, target, Ty::U32, exec_guard)?;
        }
        Ok(())
    }

    /// The whole-access MUBUF bounds verdict (without EXEC): the
    /// `OOB_SELECT` formulas over the raw `vindex`/`in_elem`/`byte_off`
    /// terms for an access of `access` bytes, plus the wrap and 48-bit
    /// space checks on the final `address`.
    ///
    /// A real `soffset` (`soffset64` here is the full register value,
    /// widened; the address component added into `address` is the
    /// dword-aligned one) enters the check only where the RDNA2 guide's
    /// Table 35 (section 8.1.5) puts it:
    /// - Raw (`stride == 0`), modes 0/1/3 (the byte-count check): mode 3's
    ///   note says "Raw: In this mode, num_records is reduced by
    ///   sgpr_offset", i.e. `byte_off64 + soffset64 + access <= num_records`
    ///   in `u64` with the full sgpr_offset; modes 0/1 take the same
    ///   reduced limit in the raw mapping this emitter has always used.
    /// - Raw mode 2: Table 35 row 2 is `(NumRecords == 0)`, "do not check
    ///   bounds" — it has no offset term, so the check stays
    ///   `num_records != 0` and the soffset only moves the address.
    /// - Structured (`stride > 0`), every mode: unchanged, soffset outside
    ///   the check — mode 0 is "(index >= NumRecords) | (offset >=
    ///   stride)" and section 8.1.5's equations put `sgpr_offset` outside
    ///   the `offset` term ("Final Address = const_base + sgpr_offset +
    ///   buffer_offset"; "the sgpr_offset is not a part of the offset
    ///   term"); the mode-3 reduction note is raw-scoped.
    /// With no soffset (`None`) the emitted check is the pre-#359 one.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mubuf_bounds(
        &self,
        writer: &mut Writer,
        size: u32,
        word3: u32,
        stride: u32,
        vindex64: u32,
        in_elem_off64: u32,
        byte_off64: u32,
        address: u32,
        base_address: u32,
        access: u32,
        soffset64: Option<u32>,
        at: usize,
    ) -> Result<u32, ShaderError> {
        let offset = at;
        let oob_shift = self.constant(Ty::U32, 28, offset)?;
        let oob_mask = self.constant(Ty::U32, 3, offset)?;
        let oob_shifted = writer.id();
        writer.op(
            OP_SHIFT_RIGHT_LOGICAL,
            &[self.u32_type, oob_shifted, word3, oob_shift],
        );
        let oob_select = writer.id();
        writer.op(
            OP_BITWISE_AND,
            &[self.u32_type, oob_select, oob_shifted, oob_mask],
        );
        let num_records64 = writer.id();
        writer.op(OP_U_CONVERT, &[self.u64_type, num_records64, size]);
        let stride64 = writer.id();
        writer.op(OP_U_CONVERT, &[self.u64_type, stride64, stride]);
        let raw_end = writer.id();
        writer.op(OP_IADD, &[self.u64_type, raw_end, byte_off64, access]);
        let raw_ok = writer.id();
        writer.op(
            OP_U_LESS_THAN_EQUAL,
            &[self.bool_type, raw_ok, raw_end, num_records64],
        );
        let nonzero_records = writer.id();
        writer.op(
            OP_I_NOT_EQUAL,
            &[self.bool_type, nonzero_records, size, self.zero],
        );
        let index_ok = writer.id();
        writer.op(
            OP_U_LESS_THAN,
            &[self.bool_type, index_ok, vindex64, num_records64],
        );
        let in_elem_end = writer.id();
        writer.op(
            OP_IADD,
            &[self.u64_type, in_elem_end, in_elem_off64, access],
        );
        let in_elem_ok = writer.id();
        writer.op(
            OP_U_LESS_THAN_EQUAL,
            &[self.bool_type, in_elem_ok, in_elem_end, stride64],
        );
        let struct0_ok = writer.id();
        writer.op(
            OP_LOGICAL_AND,
            &[self.bool_type, struct0_ok, index_ok, in_elem_ok],
        );
        let two = self.constant(Ty::U32, 2, offset)?;
        let is_oob_0 = writer.id();
        writer.op(
            OP_I_EQUAL,
            &[self.bool_type, is_oob_0, oob_select, self.zero],
        );
        let is_oob_1 = writer.id();
        writer.op(
            OP_I_EQUAL,
            &[self.bool_type, is_oob_1, oob_select, self.one],
        );
        let is_oob_2 = writer.id();
        writer.op(OP_I_EQUAL, &[self.bool_type, is_oob_2, oob_select, two]);
        // Raw (stride == 0): OOB_SELECT 0/1/3 use raw byte bounds; 2 checks num_records != 0.
        let raw_bounds = writer.id();
        writer.op(
            OP_SELECT,
            &[
                self.bool_type,
                raw_bounds,
                is_oob_2,
                nonzero_records,
                raw_ok,
            ],
        );
        // Structured (stride > 0): OOB_SELECT 0..3 per RDNA2 ISA.
        let struct_2_or_3 = writer.id();
        writer.op(
            OP_SELECT,
            &[
                self.bool_type,
                struct_2_or_3,
                is_oob_2,
                nonzero_records,
                raw_ok,
            ],
        );
        let struct_1_to_3 = writer.id();
        writer.op(
            OP_SELECT,
            &[
                self.bool_type,
                struct_1_to_3,
                is_oob_1,
                index_ok,
                struct_2_or_3,
            ],
        );
        let struct_bounds = writer.id();
        writer.op(
            OP_SELECT,
            &[
                self.bool_type,
                struct_bounds,
                is_oob_0,
                struct0_ok,
                struct_1_to_3,
            ],
        );
        let raw = writer.id();
        writer.op(OP_I_EQUAL, &[self.bool_type, raw, stride, self.zero]);
        let bounds_ok = writer.id();
        writer.op(
            OP_SELECT,
            &[self.bool_type, bounds_ok, raw, raw_bounds, struct_bounds],
        );
        let bounds_ok = match soffset64 {
            None => bounds_ok,
            Some(soff) => {
                // Raw modes 0/1/3: the reduced-limit byte check
                // (`byte_off64 + soffset64 + access <= num_records`, with
                // the full sgpr_offset). Raw mode 2 keeps `nonzero_records`
                // (Table 35 row 2 is `(NumRecords == 0)`, "do not check
                // bounds" — no offset term) and every structured mode
                // keeps `struct_bounds` (the reduction note is raw-scoped).
                let soff_end = writer.id();
                writer.op(OP_IADD, &[self.u64_type, soff_end, raw_end, soff]);
                let raw_ok_soff = writer.id();
                writer.op(
                    OP_U_LESS_THAN_EQUAL,
                    &[self.bool_type, raw_ok_soff, soff_end, num_records64],
                );
                let raw_with_soff = writer.id();
                writer.op(
                    OP_SELECT,
                    &[
                        self.bool_type,
                        raw_with_soff,
                        is_oob_2,
                        nonzero_records,
                        raw_ok_soff,
                    ],
                );
                let adjusted = writer.id();
                writer.op(
                    OP_SELECT,
                    &[self.bool_type, adjusted, raw, raw_with_soff, struct_bounds],
                );
                adjusted
            }
        };
        // A 64-bit `base + offset` wrap would point at an unrelated
        // low address; treat it as out of bounds and return 0/drop.
        let no_wrap = writer.id();
        writer.op(
            OP_U_GREATER_THAN_EQUAL,
            &[self.bool_type, no_wrap, address, base_address],
        );
        // The V# base is canonical 48-bit; every byte of the access
        // (`address..=address + access - 1`) must stay in the same canonical
        // half as `base_address` without wrapping `u64` or entering the VA hole.
        let address_limit =
            *self
                .u64_constants
                .get(&VSHARP_HALF_LIMIT)
                .ok_or(ShaderError::Unsupported {
                    offset,
                    what: "buffer address limit",
                })?;
        let one64 = *self
            .u64_constants
            .get(&1)
            .ok_or(ShaderError::Unsupported {
                offset,
                what: "buffer address one",
            })?;
        let access_last = writer.id();
        writer.op(OP_I_SUB, &[self.u64_type, access_last, access, one64]);
        let last_byte = writer.id();
        writer.op(OP_IADD, &[self.u64_type, last_byte, address, access_last]);
        let end_no_wrap = writer.id();
        writer.op(
            OP_U_GREATER_THAN_EQUAL,
            &[self.bool_type, end_no_wrap, last_byte, address],
        );
        let end_xor = writer.id();
        writer.op(
            OP_BITWISE_XOR,
            &[self.u64_type, end_xor, base_address, last_byte],
        );
        let end_in_width = writer.id();
        writer.op(
            OP_U_LESS_THAN,
            &[self.bool_type, end_in_width, end_xor, address_limit],
        );
        let in_width = writer.id();
        writer.op(
            OP_LOGICAL_AND,
            &[self.bool_type, in_width, end_no_wrap, end_in_width],
        );
        let space_ok = writer.id();
        writer.op(
            OP_LOGICAL_AND,
            &[self.bool_type, space_ok, no_wrap, in_width],
        );
        let in_bounds = writer.id();
        writer.op(
            OP_LOGICAL_AND,
            &[self.bool_type, in_bounds, bounds_ok, space_ok],
        );
        Ok(in_bounds)
    }

    pub(super) fn mubuf_inst(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let op = mubuf_op(inst).ok_or(ShaderError::Unsupported { offset, what: name })?;
        let typed = typed_access(inst);
        let Fields::Buffer {
            data,
            addr,
            rsrc,
            soffset,
            offset: immediate,
            offen,
            idxen,
            lds,
            tfe,
            cache,
            ..
        } = &inst.fields
        else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        if *lds {
            return Err(ShaderError::Unsupported {
                offset,
                what: "buffer lds",
            });
        }
        if *tfe {
            return Err(ShaderError::Unsupported {
                offset,
                what: "buffer tfe",
            });
        }
        if cache.slc {
            return Err(ShaderError::Unsupported {
                offset,
                what: "buffer slc",
            });
        }
        // A real soffset joins the final address; `mubuf_bounds` counts it
        // only in the raw-mode byte check (Table 35 mode 3's reduced
        // num_records) and refuses the unsettled modes. SGPR_NULL adds
        // nothing and keeps the existing emission.
        let soffset_slot = self.buffer_soffset_slot(
            writer,
            defined,
            inst,
            soffset,
            "buffer soffset",
            "buffer soffset is not defined",
            offset,
        )?;
        let Operand::Scalar { code: rsrc, .. } = rsrc else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "buffer descriptor",
            });
        };
        // RFC 0012 section 7.2: a static code the table does not decode is
        // refused by name, as is a typed access whose format is not a row.
        // (Runtime-format `buffer_*_format_*` is #374 and keeps the refusal
        // its own name gives it in the dispatch below.)
        let typed = match typed {
            Some((typed, Some(row))) => Some((typed, row)),
            Some((_, None)) => {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "tbuffer format code",
                });
            }
            None => None,
        };
        let expected_writes = match op {
            MubufOp::LoadDwords(_) | MubufOp::LoadSubword(_) if typed.is_some() => {
                typed.map_or(0, |(typed, _)| typed.vgprs())
            }
            MubufOp::LoadDwords(dwords) => dwords as usize,
            MubufOp::LoadSubword(_) | MubufOp::LoadSubwordD16 { .. } => 1,
            MubufOp::Atomic(_) => usize::from(cache.glc),
            MubufOp::StoreDwords(_)
            | MubufOp::StoreSubword { .. }
            | MubufOp::StoreSubwordD16 { .. } => 0,
        };
        if inst.writes.len() != expected_writes {
            return Err(ShaderError::Unsupported {
                offset,
                what: "buffer write count",
            });
        }
        let Operand::Vector { reg: addr_reg, .. } = *addr else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "buffer address",
            });
        };
        let (
            address,
            base_address,
            stride,
            vindex64,
            in_elem_off64,
            byte_off64,
            _soffset64,
            soffset_full64,
        ) = self.mubuf_address(
            writer,
            defined,
            inst,
            *rsrc,
            addr_reg,
            *idxen,
            *offen,
            *immediate,
            op.is_byte_addressed(),
            soffset_slot,
            offset,
        )?;
        let size = self.read_scalar_u32(
            defined,
            inst,
            *rsrc + 2,
            offset,
            "buffer size",
            "buffer size is not defined",
        )?;
        let word3 = self.read_scalar_u32(
            defined,
            inst,
            *rsrc + 3,
            offset,
            "buffer descriptor",
            "buffer descriptor is not defined",
        )?;
        let access = u64::from(op.access_bytes());
        let access = *self
            .u64_constants
            .get(&access)
            .ok_or(ShaderError::Unsupported {
                offset,
                what: "buffer access size",
            })?;
        let in_bounds = self.mubuf_bounds(
            writer,
            size,
            word3,
            stride,
            vindex64,
            in_elem_off64,
            byte_off64,
            address,
            base_address,
            access,
            soffset_full64,
            offset,
        )?;
        // S4c: a narrowed EXEC is one more condition on the same
        // guard, so a masked-off lane neither reads nor writes. #391: a
        // store or atomic under a widened EXEC is predicated on the exact
        // mask instead; a load keeps the widened guard.
        let side_effect = matches!(
            op,
            MubufOp::StoreDwords(_)
                | MubufOp::StoreSubword { .. }
                | MubufOp::StoreSubwordD16 { .. }
                | MubufOp::Atomic(_)
        );
        let exec_guard = if side_effect {
            self.side_effect_guard(writer, defined, inst)?
        } else {
            self.memory_guard(writer, defined, inst)?
        };
        let allowed = match exec_guard {
            Some(guard) => {
                let allowed = writer.id();
                writer.op(OP_LOGICAL_AND, &[self.bool_type, allowed, in_bounds, guard]);
                allowed
            }
            None => in_bounds,
        };

        if let Some((typed, row)) = typed {
            return self.tbuffer_access(
                writer,
                defined,
                inst,
                typed,
                row,
                address,
                allowed,
                data.as_ref(),
                offset,
            );
        }
        if self.pc_rel.is_pc_smem_base(inst, *rsrc) {
            return self.mubuf_pc_rel_load(
                writer, defined, inst, *rsrc, *immediate, *data, op, address, allowed, offset,
            );
        }
        match op {
            MubufOp::LoadDwords(dwords) => {
                let four = self.constant(Ty::U32, 4, offset)?;
                let four64 = writer.id();
                writer.op(OP_U_CONVERT, &[self.u64_type, four64, four]);
                let mut address = address;
                let function = self.guarded_load.ok_or(ShaderError::Unsupported {
                    offset,
                    what: "buffer load helper",
                })?;
                for i in 0..dwords as usize {
                    let (_, value) = inst.writes[i];
                    let dst = self.slot(value, offset)?;
                    let target = if self.uses_exec { writer.id() } else { dst };
                    writer.op(
                        OP_FUNCTION_CALL,
                        &[self.u32_type, target, function, address, allowed],
                    );
                    self.finish_vector_pc_safe(writer, defined, inst, value, target, Ty::U32)?;
                    if i + 1 < dwords as usize {
                        let next = writer.id();
                        writer.op(OP_IADD, &[self.u64_type, next, address, four64]);
                        address = next;
                    }
                }
            }
            MubufOp::LoadSubword(kind) => {
                let (_, value) = inst.writes[0];
                self.emit_phys_subword_load(
                    writer, defined, inst, value, address, kind, allowed, offset,
                )?;
            }
            MubufOp::LoadSubwordD16 { kind, high } => {
                let Some(Operand::Vector { reg: data_reg, .. }) = *data else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "load destination",
                    });
                };
                let function =
                    self.phys_subword_loads[kind.index()].ok_or(ShaderError::Unsupported {
                        offset,
                        what: "subword load helper",
                    })?;
                let (word0_addr, byte_in_word) =
                    self.split_phys_byte_address(writer, address, offset)?;
                let loaded = writer.id();
                writer.op(
                    OP_FUNCTION_CALL,
                    &[
                        self.u32_type,
                        loaded,
                        function,
                        word0_addr,
                        byte_in_word,
                        allowed,
                    ],
                );
                let (_, value) = inst.writes[0];
                let old = self.old_dst_for_half(writer, defined, inst, data_reg, value, high)?;
                let half = self.mask16(writer, loaded, offset)?;
                let combined = self.insert_half(writer, old, half, high, offset)?;
                if !self.uses_exec {
                    let dst = self.slot(value, offset)?;
                    writer.op(OP_COPY_OBJECT, &[self.u32_type, dst, combined]);
                }
                self.finish_vector_pc_safe(writer, defined, inst, value, combined, Ty::U32)?;
            }
            MubufOp::StoreDwords(dwords) => {
                let four = self.constant(Ty::U32, 4, offset)?;
                let four64 = writer.id();
                writer.op(OP_U_CONVERT, &[self.u64_type, four64, four]);
                let mut address = address;
                let function = self.guarded_store.ok_or(ShaderError::Unsupported {
                    offset,
                    what: "buffer store helper",
                })?;
                let Some(Operand::Vector { reg, .. }) = data else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "store data",
                    });
                };
                for i in 0..dwords as usize {
                    let stored = self.read_vdata_u32(
                        writer,
                        defined,
                        inst,
                        reg + i as u8,
                        false,
                        "store value",
                        offset,
                    )?;
                    let out = writer.id();
                    writer.op(
                        OP_FUNCTION_CALL,
                        &[self.void_type, out, function, address, stored, allowed],
                    );
                    if i + 1 < dwords as usize {
                        let next = writer.id();
                        writer.op(OP_IADD, &[self.u64_type, next, address, four64]);
                        address = next;
                    }
                }
            }
            MubufOp::StoreSubword { is_16bit } => {
                let Some(Operand::Vector { reg, .. }) = data else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "store data",
                    });
                };
                self.emit_phys_subword_store(
                    writer, defined, inst, *reg, address, is_16bit, allowed, offset,
                )?;
            }
            MubufOp::StoreSubwordD16 { is_16bit } => {
                let Some(Operand::Vector { reg, .. }) = data else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "store data",
                    });
                };
                let function = self.phys_subword_stores[usize::from(is_16bit)].ok_or(
                    ShaderError::Unsupported {
                        offset,
                        what: "subword store helper",
                    },
                )?;
                let raw =
                    self.read_vdata_u32(writer, defined, inst, *reg, false, "store value", offset)?;
                let stored = self.shift_half(writer, raw, true, offset)?;
                let (word0_addr, byte_in_word) =
                    self.split_phys_byte_address(writer, address, offset)?;
                let out = writer.id();
                writer.op(
                    OP_FUNCTION_CALL,
                    &[
                        self.void_type,
                        out,
                        function,
                        word0_addr,
                        byte_in_word,
                        stored,
                        allowed,
                    ],
                );
            }
            MubufOp::Atomic(spec) => {
                let Some(Operand::Vector { reg, .. }) = data else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "atomic data",
                    });
                };
                let ret_value = cache.glc.then(|| inst.writes[0].1);
                self.emit_phys_atomic(
                    writer, defined, inst, spec, address, *reg, ret_value, exec_guard, allowed,
                    offset,
                )?;
            }
        }
        Ok(())
    }

    pub(super) fn global_inst(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let op = parse_global(name).ok_or(ShaderError::Unsupported { offset, what: name })?;
        let Fields::Flat {
            dst,
            addr,
            data,
            saddr,
            offset: global,
            lds,
            cache,
        } = &inst.fields
        else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        if *lds {
            return Err(ShaderError::Unsupported {
                offset,
                what: "global lds",
            });
        }
        if cache.slc {
            return Err(ShaderError::Unsupported {
                offset,
                what: "global slc",
            });
        }
        let Some(Operand::Scalar { code: saddr, .. }) = saddr else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "global access without an sgpr base",
            });
        };
        let address = self.global_address(
            writer,
            defined,
            inst,
            *saddr,
            addr.as_ref(),
            i64::from(*global),
            offset,
            None,
            None,
        )?;
        // #391: stores and atomics take the exact guard under WQM; loads
        // keep the widened one.
        let guard = if matches!(
            op,
            GlobalOp::StoreDwords(_) | GlobalOp::StoreSubword { .. } | GlobalOp::Atomic(_)
        ) {
            self.side_effect_guard(writer, defined, inst)?
        } else {
            self.memory_guard(writer, defined, inst)?
        };
        if self.pc_rel.is_pc_global_addr(inst, *saddr, addr.as_ref()) {
            return self
                .global_pc_rel_load(writer, defined, inst, *dst, op, address, guard, offset);
        }
        let find_dst_reg = |dst_reg: u8| -> Result<Value, ShaderError> {
            inst.writes
                .iter()
                .find(|(reg2, _)| *reg2 == Reg::V(dst_reg))
                .map(|(_, value)| *value)
                .ok_or(ShaderError::Unsupported {
                    offset,
                    what: "load result",
                })
        };
        let find_dst = || -> Result<Value, ShaderError> {
            let Some(Operand::Vector { reg, .. }) = dst else {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "load destination",
                });
            };
            find_dst_reg(*reg)
        };
        let make_four64 = |writer: &mut Writer, dwords: u32| -> Result<Option<u32>, ShaderError> {
            if dwords > 1 {
                let four = self.constant(Ty::U32, 4, offset)?;
                let id = writer.id();
                writer.op(OP_U_CONVERT, &[self.u64_type, id, four]);
                Ok(Some(id))
            } else {
                Ok(None)
            }
        };
        match op {
            GlobalOp::LoadDwords(dwords) => {
                let Some(Operand::Vector { reg, .. }) = dst else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "load destination",
                    });
                };
                if inst.writes.len() != dwords as usize {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "load result",
                    });
                }
                let four64 = make_four64(writer, dwords)?;
                let mut address = address;
                for i in 0..dwords as usize {
                    let dst_reg = reg.checked_add(i as u8).ok_or(ShaderError::Unsupported {
                        offset,
                        what: "load destination",
                    })?;
                    let value = find_dst_reg(dst_reg)?;
                    let slot = self.slot(value, offset)?;
                    let target = if self.uses_exec { writer.id() } else { slot };
                    match guard {
                        Some(guard) => {
                            let function = self.guarded_load.ok_or(ShaderError::Unsupported {
                                offset,
                                what: "guarded load helper",
                            })?;
                            writer.op(
                                OP_FUNCTION_CALL,
                                &[self.u32_type, target, function, address, guard],
                            );
                        }
                        None => {
                            let pointer = writer.id();
                            writer.op(OP_CONVERT_U_TO_PTR, &[self.value_pointer, pointer, address]);
                            writer.op(
                                OP_LOAD,
                                &[self.u32_type, target, pointer, MEMORY_ACCESS_ALIGNED, 4],
                            );
                        }
                    }
                    self.finish_vector_pc_safe(writer, defined, inst, value, target, Ty::U32)?;
                    if let Some(four64) = four64
                        && i + 1 < dwords as usize
                    {
                        let next = writer.id();
                        writer.op(OP_IADD, &[self.u64_type, next, address, four64]);
                        address = next;
                    }
                }
            }
            GlobalOp::LoadSubword(kind) => {
                let value = find_dst()?;
                let allowed = guard.unwrap_or(self.true_id);
                self.emit_phys_subword_load(
                    writer, defined, inst, value, address, kind, allowed, offset,
                )?;
            }
            GlobalOp::StoreDwords(dwords) => {
                let Some(Operand::Vector { reg, .. }) = data else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "store data",
                    });
                };
                let four64 = make_four64(writer, dwords)?;
                let mut address = address;
                for i in 0..dwords as usize {
                    let data_reg = reg.checked_add(i as u8).ok_or(ShaderError::Unsupported {
                        offset,
                        what: "store data",
                    })?;
                    let stored = self.read_vdata_u32(
                        writer,
                        defined,
                        inst,
                        data_reg,
                        true,
                        "store value",
                        offset,
                    )?;
                    match guard {
                        Some(guard) => {
                            let function = self.guarded_store.ok_or(ShaderError::Unsupported {
                                offset,
                                what: "guarded store helper",
                            })?;
                            let out = writer.id();
                            writer.op(
                                OP_FUNCTION_CALL,
                                &[self.void_type, out, function, address, stored, guard],
                            );
                        }
                        None => {
                            let pointer = writer.id();
                            writer.op(OP_CONVERT_U_TO_PTR, &[self.value_pointer, pointer, address]);
                            writer.op(OP_STORE, &[pointer, stored, MEMORY_ACCESS_ALIGNED, 4]);
                        }
                    }
                    if let Some(four64) = four64
                        && i + 1 < dwords as usize
                    {
                        let next = writer.id();
                        writer.op(OP_IADD, &[self.u64_type, next, address, four64]);
                        address = next;
                    }
                }
            }
            GlobalOp::StoreSubword { is_16bit } => {
                let Some(Operand::Vector { reg, .. }) = data else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "store data",
                    });
                };
                let allowed = guard.unwrap_or(self.true_id);
                self.emit_phys_subword_store(
                    writer, defined, inst, *reg, address, is_16bit, allowed, offset,
                )?;
            }
            GlobalOp::Atomic(spec) => {
                let Some(Operand::Vector { reg, .. }) = data else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "atomic data",
                    });
                };
                let ret_value = if cache.glc { Some(find_dst()?) } else { None };
                let allowed = guard.unwrap_or(self.true_id);
                self.emit_phys_atomic(
                    writer, defined, inst, spec, address, *reg, ret_value, guard, allowed, offset,
                )?;
            }
        }
        Ok(())
    }

    pub(super) fn scratch_inst(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let op = parse_scratch(name).ok_or(ShaderError::Unsupported { offset, what: name })?;
        let Fields::Flat {
            dst,
            addr,
            data,
            saddr,
            offset: imm,
            lds,
            cache,
        } = &inst.fields
        else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        if *lds {
            return Err(ShaderError::Unsupported {
                offset,
                what: "scratch lds",
            });
        }
        if cache.slc {
            return Err(ShaderError::Unsupported {
                offset,
                what: "scratch slc",
            });
        }
        let scratch_var = self.scratch_var.ok_or(ShaderError::Unsupported {
            offset,
            what: "scratch allocation",
        })?;
        let base = match saddr {
            Some(Operand::Scalar { code, .. }) if *code != crate::gfx10::NULL => self
                .read_scalar_u32(
                    defined,
                    inst,
                    *code,
                    offset,
                    "scratch saddr",
                    "scratch saddr is not defined",
                )?,
            _ => match addr {
                Some(Operand::Vector { reg, .. }) => self.read_vdata_u32(
                    writer,
                    defined,
                    inst,
                    *reg,
                    false,
                    "scratch offset",
                    offset,
                )?,
                _ => self.zero,
            },
        };
        let byte_off = if *imm != 0 {
            let imm_u32 = i32::from(*imm) as u32;
            let imm_c = self.constant(Ty::U32, imm_u32, offset)?;
            let sum = writer.id();
            writer.op(OP_IADD, &[self.u32_type, sum, base, imm_c]);
            sum
        } else {
            base
        };
        let guard = self.memory_guard(writer, defined, inst)?;
        match op {
            ScratchOp::LoadDwords(dwords) | ScratchOp::StoreDwords(dwords) => {
                let two = self.constant(Ty::U32, 2, offset)?;
                let word_idx = writer.id();
                writer.op(
                    OP_SHIFT_RIGHT_LOGICAL,
                    &[self.u32_type, word_idx, byte_off, two],
                );
                let limit =
                    self.scratch_dwords
                        .checked_sub(dwords)
                        .ok_or(ShaderError::Unsupported {
                            offset,
                            what: "scratch allocation",
                        })?;
                let limit_c = self.constant(Ty::U32, limit, offset)?;
                let in_bounds = writer.id();
                writer.op(
                    OP_U_LESS_THAN_EQUAL,
                    &[self.bool_type, in_bounds, word_idx, limit_c],
                );
                let allowed = match guard {
                    Some(g) => {
                        let a = writer.id();
                        writer.op(OP_LOGICAL_AND, &[self.bool_type, a, in_bounds, g]);
                        a
                    }
                    None => in_bounds,
                };
                if matches!(op, ScratchOp::LoadDwords(_)) {
                    let function = self.scratch_load.ok_or(ShaderError::Unsupported {
                        offset,
                        what: "scratch load helper",
                    })?;
                    let Some(Operand::Vector { reg, .. }) = dst else {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "load destination",
                        });
                    };
                    if inst.writes.len() != dwords as usize {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "scratch write count",
                        });
                    }
                    let mut idx = word_idx;
                    for i in 0..dwords as usize {
                        let (_, value) = inst
                            .writes
                            .iter()
                            .find(|(r, _)| *r == Reg::V(*reg + i as u8))
                            .copied()
                            .ok_or(ShaderError::Unsupported {
                                offset,
                                what: "load result",
                            })?;
                        let slot = self.slot(value, offset)?;
                        let target = if self.uses_exec { writer.id() } else { slot };
                        writer.op(
                            OP_FUNCTION_CALL,
                            &[self.u32_type, target, function, scratch_var, idx, allowed],
                        );
                        self.finish_vector_pc_safe(writer, defined, inst, value, target, Ty::U32)?;
                        if i + 1 < dwords as usize {
                            let next = writer.id();
                            writer.op(OP_IADD, &[self.u32_type, next, idx, self.one]);
                            idx = next;
                        }
                    }
                } else {
                    let function = self.scratch_store.ok_or(ShaderError::Unsupported {
                        offset,
                        what: "scratch store helper",
                    })?;
                    let Some(Operand::Vector { reg, .. }) = data else {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "store data",
                        });
                    };
                    let mut idx = word_idx;
                    for i in 0..dwords as usize {
                        let stored = self.read_vdata_u32(
                            writer,
                            defined,
                            inst,
                            *reg + i as u8,
                            false,
                            "store value",
                            offset,
                        )?;
                        let out = writer.id();
                        writer.op(
                            OP_FUNCTION_CALL,
                            &[
                                self.void_type,
                                out,
                                function,
                                scratch_var,
                                idx,
                                stored,
                                allowed,
                            ],
                        );
                        if i + 1 < dwords as usize {
                            let next = writer.id();
                            writer.op(OP_IADD, &[self.u32_type, next, idx, self.one]);
                            idx = next;
                        }
                    }
                }
            }
            ScratchOp::LoadSubword(_) | ScratchOp::StoreSubword { .. } => {
                let scratch_bytes = self.scratch_dwords * 4;
                let limit = scratch_bytes.checked_sub(op.access_bytes()).ok_or(
                    ShaderError::Unsupported {
                        offset,
                        what: "scratch allocation",
                    },
                )?;
                let limit_c = self.constant(Ty::U32, limit, offset)?;
                let in_bounds = writer.id();
                writer.op(
                    OP_U_LESS_THAN_EQUAL,
                    &[self.bool_type, in_bounds, byte_off, limit_c],
                );
                let allowed = match guard {
                    Some(g) => {
                        let a = writer.id();
                        writer.op(OP_LOGICAL_AND, &[self.bool_type, a, in_bounds, g]);
                        a
                    }
                    None => in_bounds,
                };
                let two = self.constant(Ty::U32, 2, offset)?;
                let three = self.constant(Ty::U32, 3, offset)?;
                let word_idx = writer.id();
                writer.op(
                    OP_SHIFT_RIGHT_LOGICAL,
                    &[self.u32_type, word_idx, byte_off, two],
                );
                let byte_in_word = writer.id();
                writer.op(
                    OP_BITWISE_AND,
                    &[self.u32_type, byte_in_word, byte_off, three],
                );
                match op {
                    ScratchOp::LoadSubword(kind) => {
                        let function = self.scratch_subword_loads[kind.index()].ok_or(
                            ShaderError::Unsupported {
                                offset,
                                what: "scratch subword load helper",
                            },
                        )?;
                        let Some(Operand::Vector { reg, .. }) = dst else {
                            return Err(ShaderError::Unsupported {
                                offset,
                                what: "load destination",
                            });
                        };
                        let (_, value) = inst
                            .writes
                            .iter()
                            .find(|(r, _)| *r == Reg::V(*reg))
                            .copied()
                            .ok_or(ShaderError::Unsupported {
                                offset,
                                what: "load result",
                            })?;
                        let slot = self.slot(value, offset)?;
                        let target = if self.uses_exec { writer.id() } else { slot };
                        writer.op(
                            OP_FUNCTION_CALL,
                            &[
                                self.u32_type,
                                target,
                                function,
                                scratch_var,
                                word_idx,
                                byte_in_word,
                                allowed,
                            ],
                        );
                        self.finish_vector_pc_safe(writer, defined, inst, value, target, Ty::U32)?;
                    }
                    ScratchOp::StoreSubword { is_16bit } => {
                        let function = self.scratch_subword_stores[usize::from(is_16bit)].ok_or(
                            ShaderError::Unsupported {
                                offset,
                                what: "scratch subword store helper",
                            },
                        )?;
                        let Some(Operand::Vector { reg, .. }) = data else {
                            return Err(ShaderError::Unsupported {
                                offset,
                                what: "store data",
                            });
                        };
                        let stored = self.read_vdata_u32(
                            writer,
                            defined,
                            inst,
                            *reg,
                            false,
                            "store value",
                            offset,
                        )?;
                        let out = writer.id();
                        writer.op(
                            OP_FUNCTION_CALL,
                            &[
                                self.void_type,
                                out,
                                function,
                                scratch_var,
                                word_idx,
                                byte_in_word,
                                stored,
                                allowed,
                            ],
                        );
                    }
                    _ => unreachable!(),
                }
            }
        }
        Ok(())
    }

    pub(super) fn memory_guard(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<Option<u32>, ShaderError> {
        if !self.uses_exec {
            return Ok(self
                .efem_entry_exec
                .then(|| self.entry_exec_id.get().expect("efem entry_exec")));
        }
        if self.checked_exec_guard_value(defined, inst)?.is_none() {
            return Ok(None);
        }
        Ok(Some(self.exec_lane_bool(writer, defined, inst)?))
    }

    pub(super) fn side_effect_guard(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<Option<u32>, ShaderError> {
        if !self.uses_exec {
            return Ok(self
                .efem_entry_exec
                .then(|| self.entry_exec_id.get().expect("efem entry_exec")));
        }
        let Some(value) = self.checked_exec_guard_value(defined, inst)? else {
            return Ok(None);
        };
        let offset = inst.machine.offset;
        if self.stage == Stage::Fragment {
            let atomic_returns = is_returning_atomic(inst);
            let atomic_dst = atomic_returns.then(|| returning_atomic_dst(inst)).flatten();
            return Ok(Some(self.fragment_side_effect_guard_with_dst(
                writer,
                defined,
                value,
                atomic_returns,
                atomic_dst,
                offset,
            )?));
        }
        Ok(Some(self.exec_lane_bool(writer, defined, inst)?))
    }

    fn checked_exec_guard_value(
        &self,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<Option<Value>, ShaderError> {
        if !self.uses_exec {
            return Ok(None);
        }
        let offset = inst.machine.offset;
        let value = inst
            .read(Reg::S(crate::ir::EXEC))
            .ok_or(ShaderError::Unsupported {
                offset,
                what: "exec mask",
            })?;
        if !defined.contains(&value) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "exec mask is not defined",
            });
        }
        if self.program.wave64 {
            let hi = inst
                .read(Reg::S(crate::ir::EXEC + 1))
                .ok_or(ShaderError::Unsupported {
                    offset,
                    what: "exec mask",
                })?;
            if !defined.contains(&hi) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "exec mask is not defined",
                });
            }
        }
        if !(memory_guard_needed(self.program, inst) || self.efem_entry_exec) {
            return Ok(None);
        }
        Ok(Some(value))
    }

    pub(super) fn fragment_side_effect_guard_id(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        exec_value: Value,
        atomic_returns: bool,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        self.fragment_side_effect_guard_with_dst(
            writer,
            defined,
            exec_value,
            atomic_returns,
            None,
            offset,
        )
    }

    pub(super) fn fragment_side_effect_guard_with_dst(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        exec_value: Value,
        atomic_returns: bool,
        atomic_dst: Option<Value>,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        if self
            .wqm
            .exec_known_zero_sites
            .contains(&(offset, exec_value))
        {
            return Ok(self.false_id);
        }
        let mut fallback_guard = || -> Result<u32, ShaderError> {
            if self.helper_lane_policy == HelperLanePolicy::Strict {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "side effect in wqm",
                });
            }
            let exec_id = self.slot(exec_value, offset)?;
            let not_helper = self.not_helper_invocation(writer, offset, "side effect in wqm")?;
            Ok(self.logical_and(writer, exec_id, not_helper))
        };
        match self.wqm.origin_of(exec_value) {
            WqmOrigin::Exact => self.slot(exec_value, offset),
            WqmOrigin::WidenedFrom(exact) => {
                if !defined.contains(&exact)
                    || (atomic_returns && !self.wqm.returning_atomic_allowed(&[exact], atomic_dst))
                {
                    return fallback_guard();
                }
                let exact_id = self.slot(exact, offset)?;
                if self.wqm.wqm_exact_root.get(&exec_value) == Some(&exact) {
                    Ok(exact_id)
                } else {
                    let exec_id = self.slot(exec_value, offset)?;
                    let guard = writer.id();
                    writer.op(OP_LOGICAL_AND, &[self.bool_type, guard, exec_id, exact_id]);
                    Ok(guard)
                }
            }
            WqmOrigin::WidenedChain(chain) => {
                let vals = chain.values();
                if vals.iter().any(|m| !defined.contains(m))
                    || (atomic_returns && !self.wqm.returning_atomic_allowed(vals, atomic_dst))
                {
                    return fallback_guard();
                }
                let mut guard = self.slot(exec_value, offset)?;
                for &m in vals {
                    let m_id = self.slot(m, offset)?;
                    let next = writer.id();
                    writer.op(OP_LOGICAL_AND, &[self.bool_type, next, guard, m_id]);
                    guard = next;
                }
                Ok(guard)
            }
            WqmOrigin::Top | WqmOrigin::Unknown => fallback_guard(),
        }
    }
}
