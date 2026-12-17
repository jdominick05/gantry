//! RFC 0013 section 7: the guarded SMEM read through a descriptor-heap root.
//!
//! A heap root is a `uvec4` in the push block: words 0-1 hold the heap's
//! address, word 2 its size in bytes. The program's SMEM base is the heap
//! pointer SGPR (the value itself is never read); the access is
//! `base + (immediate + soffset)` with every component's low two bits ignored.
//! Every dword is checked against the size, and the load is made through a
//! select, never a branch, so no module dereferences an address outside the
//! heap, whatever index the program computes.
use super::*;

impl StageEmit<'_> {
    /// The high dword of an SMEM pair whose low SGPR is a heap pointer: a
    /// program constant (the one-SGPR form), or the heap root's own high SGPR
    /// (the two-SGPR form). Either way its value is ignored; the field's
    /// address is the base.
    fn heap_pair_high(
        &self,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        base: u8,
        member_index: usize,
        at: usize,
    ) -> Result<(), ShaderError> {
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
        match self.root_ptrs.get(&hi_val) {
            Some(PtrClass::HeapHi(member)) if *member == member_index => Ok(()),
            Some(class) => Err(ShaderError::Unsupported {
                offset: at,
                what: class.read_as_data(),
            }),
            None if self.const_u32.contains_key(&hi_val) => Ok(()),
            None => Err(ShaderError::Unsupported {
                offset: at,
                what: PtrClass::Heap(member_index).high_word(),
            }),
        }
    }

    fn heap_u64_constant(&self, bits: u64, at: usize) -> Result<u32, ShaderError> {
        self.u64_constants
            .get(&bits)
            .copied()
            .ok_or(ShaderError::Unsupported {
                offset: at,
                what: "heap offset",
            })
    }

    /// `s_load_dword{,x2,x4,x8,x16}` whose base pair starts at a heap pointer
    /// (RFC 0013 section 7.2). With `o` the 64-bit sum of the aligned
    /// immediate and the aligned register offset, dword `i` is read when
    /// `!neg && o < size && size - o >= 4 * i + 4` and is zero otherwise; a
    /// negative immediate is out of range whatever the register adds back.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn smem_heap_load(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        member_index: usize,
        base: u8,
        soffset: &Operand,
        immediate: i32,
        dwords: usize,
        at: usize,
    ) -> Result<(), ShaderError> {
        self.heap_pair_high(defined, inst, base, member_index, at)?;
        let Operand::Scalar { code, .. } = soffset else {
            return Err(ShaderError::Unsupported {
                offset: at,
                what: "smem soffset",
            });
        };
        // On GFX10 only SGPR_NULL means "no register offset".
        let register_offset = if *code == crate::gfx10::NULL {
            None
        } else {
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
            Some(self.slot(value, at)?)
        };

        // The sign of the 21-bit immediate is static: a negative one reads
        // zero for every dword, so nothing is loaded.
        if immediate < 0 {
            for &(_, value) in &inst.writes {
                let dst = self.slot(value, at)?;
                writer.op(OP_COPY_OBJECT, &[self.u32_type, dst, self.zero]);
                defined.insert(value);
            }
            return Ok(());
        }

        let &(lo, hi, size) = self
            .heap_parts
            .get(&member_index)
            .ok_or(ShaderError::Malformed("heap pointer missing push field"))?;
        let lo = self.mask_dword(writer, lo, 0xFFFF_FFFC, at)?;
        let hi = self.mask_dword(writer, hi, 0xFFFF, at)?;
        let packed = self.pack_u64(writer, lo, hi);
        let shift16 = self.constant(Ty::U32, 16, at)?;
        let shl = writer.id();
        writer.op(
            OP_SHIFT_LEFT_LOGICAL,
            &[self.u64_type, shl, packed, shift16],
        );
        let heap = writer.id();
        writer.op(
            OP_SHIFT_RIGHT_ARITHMETIC,
            &[self.u64_type, heap, shl, shift16],
        );
        let size64 = writer.id();
        writer.op(OP_U_CONVERT, &[self.u64_type, size64, size]);

        let aligned_immediate = self.heap_u64_constant(u64::from((immediate & !3) as u32), at)?;
        let offset = match register_offset {
            None => aligned_immediate,
            Some(register) => {
                let mask = self.u32_constants.get(&0xFFFF_FFFC).copied().ok_or(
                    ShaderError::Unsupported {
                        offset: at,
                        what: "smem soffset",
                    },
                )?;
                let aligned = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, aligned, register, mask]);
                let wide = writer.id();
                writer.op(OP_U_CONVERT, &[self.u64_type, wide, aligned]);
                let sum = writer.id();
                writer.op(OP_IADD, &[self.u64_type, sum, wide, aligned_immediate]);
                sum
            }
        };
        let in_range = writer.id();
        writer.op(OP_U_LESS_THAN, &[self.bool_type, in_range, offset, size64]);
        let available = writer.id();
        writer.op(OP_I_SUB, &[self.u64_type, available, size64, offset]);

        for (i, &(_, value)) in inst.writes.iter().enumerate() {
            let end = self.heap_u64_constant(4 * i as u64 + 4, at)?;
            let step = self.heap_u64_constant(4 * i as u64, at)?;
            let fits = writer.id();
            writer.op(
                OP_U_GREATER_THAN_EQUAL,
                &[self.bool_type, fits, available, end],
            );
            let ok = writer.id();
            writer.op(OP_LOGICAL_AND, &[self.bool_type, ok, in_range, fits]);
            let displaced = writer.id();
            writer.op(OP_IADD, &[self.u64_type, displaced, offset, step]);
            let target = writer.id();
            writer.op(OP_IADD, &[self.u64_type, target, heap, displaced]);
            // The select keeps the dereferenced address inside the heap even
            // when the access is out of range.
            let address = writer.id();
            writer.op(OP_SELECT, &[self.u64_type, address, ok, target, heap]);
            let pointer = writer.id();
            writer.op(OP_CONVERT_U_TO_PTR, &[self.value_pointer, pointer, address]);
            let loaded = writer.id();
            writer.op(OP_LOAD, &[self.u32_type, loaded, pointer, 2, 4]);
            let result = writer.id();
            writer.op(OP_SELECT, &[self.u32_type, result, ok, loaded, self.zero]);
            let dst = self.slot(value, at)?;
            writer.op(OP_COPY_OBJECT, &[self.u32_type, dst, result]);
            defined.insert(value);
        }
        debug_assert_eq!(inst.writes.len(), dwords);
        Ok(())
    }
}
