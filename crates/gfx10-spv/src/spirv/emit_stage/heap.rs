//! RFC 0013 section 7: the guarded SMEM read through a descriptor-heap root.
//!
//! A heap root is a `uvec4` in the push block: words 0-1 hold the heap's
//! address, word 2 its size in bytes. The program's SMEM base is the heap
//! pointer SGPR (the value itself is never read); the access is
//! `base + (immediate + soffset)` with every component's low two bits ignored.
//! A wave-uniform outer branch checks `heap != 0 && size >= 4` so a zeroed or
//! empty heap field skips the physical load entirely. Inside the non-empty
//! branch, each dword's bounds and address-wrap check stays branchless via a
//! safe-address `OpSelect` back to the heap base (so software masked-load
//! lowering never dereferences an unmapped out-of-range lane).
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
        if !defined.contains(&hi_val) || self.scratch_undef_sgprs.contains(&hi_val) {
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

    /// A heap's canonical address, its size in bytes, and whether it holds a dword at all.
    fn heap_view(
        &self,
        writer: &mut Writer,
        member_index: usize,
        at: usize,
    ) -> Result<(u32, u32, u32), ShaderError> {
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
        let zero64 = self.heap_u64_constant(0, at)?;
        let four64 = self.heap_u64_constant(4, at)?;
        let heap_nz = writer.id();
        writer.op(OP_I_NOT_EQUAL, &[self.bool_type, heap_nz, heap, zero64]);
        let has_dword = writer.id();
        writer.op(
            OP_U_GREATER_THAN_EQUAL,
            &[self.bool_type, has_dword, size64, four64],
        );
        let heap_valid = writer.id();
        writer.op(
            OP_LOGICAL_AND,
            &[self.bool_type, heap_valid, heap_nz, has_dword],
        );
        Ok((heap, size64, heap_valid))
    }

    /// Load the heap dwords that many instructions read at one fixed offset, once, in the entry
    /// block. An unrolled loop can fetch one descriptor thousands of times. The offset depends on
    /// nothing the program computes, a heap does not change while a shader runs, and a load that
    /// no path needs is guarded like every other, so its place does not matter.
    pub(super) fn load_shared_heap_dwords(&self, writer: &mut Writer) -> Result<(), ShaderError> {
        const MIN_SITES: usize = 4;
        let mut sites: BTreeMap<(usize, i32, usize), usize> = BTreeMap::new();
        for (bi, block) in self.program.blocks.iter().enumerate() {
            for (ii, inst) in block.insts.iter().enumerate() {
                let Fields::Smem {
                    base: Operand::Scalar { code: base, .. },
                    offset,
                    soffset: Operand::Scalar { code: soffset, .. },
                    ..
                } = &inst.fields
                else {
                    continue;
                };
                if !inst.name().starts_with("s_load_dword")
                    || *soffset != crate::gfx10::NULL
                    || *offset < 0
                    || self.wait_loads.contains(&(bi, ii))
                {
                    continue;
                }
                let class = inst.read(Reg::S(*base)).and_then(|v| self.root_ptrs.get(&v));
                if let Some(&PtrClass::Heap(member)) = class {
                    for i in 0..inst.writes.len() {
                        *sites.entry((member, *offset & !3, i)).or_default() += 1;
                    }
                }
            }
        }
        sites.retain(|_, count| *count >= MIN_SITES);
        let mut views = HashMap::new();
        for (member, immediate, i) in sites.into_keys() {
            let (heap, size64, heap_valid) = match views.get(&member) {
                Some(&view) => view,
                None => {
                    let view = self.heap_view(writer, member, 0)?;
                    views.insert(member, view);
                    view
                }
            };
            let offset = self.heap_u64_constant(u64::from(immediate as u32), 0)?;
            let step = self.heap_u64_constant(4 * i as u64, 0)?;
            let in_range = writer.id();
            writer.op(OP_U_LESS_THAN, &[self.bool_type, in_range, offset, size64]);
            let available = writer.id();
            writer.op(OP_I_SUB, &[self.u64_type, available, size64, offset]);
            let helper = self
                .heap_load_dword
                .ok_or(ShaderError::Malformed("heap load helper missing"))?;
            let result = writer.id();
            let call = [
                self.u32_type, result, helper, heap, offset, available, in_range, step, heap_valid,
            ];
            writer.op(OP_FUNCTION_CALL, &call);
            self.heap_shared
                .borrow_mut()
                .insert((member, immediate, i), result);
        }
        Ok(())
    }

    /// `s_load_dword{,x2,x4,x8,x16}` whose base pair starts at a heap pointer
    /// (RFC 0013 section 7.2). With `o` the 64-bit sum of the aligned
    /// immediate and the aligned register offset, dword `i` is read when
    /// `!neg && o < size && size - o >= 4 * i + 4` with a non-zero base and no
    /// address wrap, and is zero otherwise; a negative immediate is out of
    /// range whatever the register adds back.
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
            Some(self.slot(value, at)?)
        };

        // The sign of the 21-bit immediate is static: a negative one reads
        // zero for every dword, so nothing is loaded.
        if immediate < 0 {
            for &(_, value) in &inst.writes {
                self.copy_value(writer, value, self.zero, Ty::U32, at)?;
                defined.insert(value);
            }
            return Ok(());
        }

        if let (None, false) = (register_offset, self.is_wait_load()) {
            let shared = self.heap_shared.borrow();
            let found: Option<Vec<u32>> = (0..dwords)
                .map(|i| shared.get(&(member_index, immediate & !3, i)).copied())
                .collect();
            if let Some(found) = found {
                for (&(_, value), result) in inst.writes.iter().zip(found) {
                    self.copy_value(writer, value, result, Ty::U32, at)?;
                    defined.insert(value);
                }
                return Ok(());
            }
        }

        let (heap, size64, heap_valid) = self.heap_view(writer, member_index, at)?;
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

        let helper = if self.is_wait_load() {
            self.heap_atomic_load_dword
        } else {
            self.heap_load_dword
        }
        .ok_or(ShaderError::Malformed("heap load helper missing"))?;
        for (i, &(_, value)) in inst.writes.iter().enumerate() {
            let step = self.heap_u64_constant(4 * i as u64, at)?;
            let result = writer.id();
            writer.op(
                OP_FUNCTION_CALL,
                &[
                    self.u32_type,
                    result,
                    helper,
                    heap,
                    offset,
                    available,
                    in_range,
                    step,
                    heap_valid,
                ],
            );
            self.copy_value(writer, value, result, Ty::U32, at)?;
            defined.insert(value);
        }
        debug_assert_eq!(inst.writes.len(), dwords);
        Ok(())
    }
}
