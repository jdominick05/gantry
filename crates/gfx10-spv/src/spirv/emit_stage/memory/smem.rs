//! Scalar memory loads (s_load_dwordx*, s_buffer_load_dword*).
use super::*;

impl StageEmit<'_> {
    pub(in crate::spirv::emit_stage) fn smem_load(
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
        let _ = base.checked_add(1).ok_or(ShaderError::Unsupported {
            offset,
            what: "address component",
        })?;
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
        if !self.is_non_pc_base_with_pc_zero_hi(inst, *base)
            && self.pc_rel.is_pc_smem_base(inst, *base)
        {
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
        let wait_load = self.is_wait_load();
        for i in 0..dwords {
            let pointer = writer.id();
            writer.op(OP_CONVERT_U_TO_PTR, &[self.value_pointer, pointer, address]);
            let loaded = writer.id();
            if wait_load {
                let scope = self.constant(Ty::U32, SCOPE_DEVICE, offset)?;
                let semantics = self.constant(Ty::U32, MEMORY_SEMANTICS_DEVICE_ACQUIRE, offset)?;
                writer.op(
                    OP_ATOMIC_LOAD,
                    &[self.u32_type, loaded, pointer, scope, semantics],
                );
            } else {
                writer.op(OP_LOAD, &[self.u32_type, loaded, pointer, 2, 4]);
            }
            let (_, value) = inst.writes[i];
            self.copy_value(writer, value, loaded, Ty::U32, offset)?;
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

    /// The first byte offset an `s_buffer_load_dword*` may not read, one value
    /// for all its dwords: 0 for a base of 0, else the smaller of the byte
    /// limit and the offset at which the address would leave the base's
    /// canonical half.
    ///
    /// A dword at checked offset `o >= 0` has the address `base + o - (imm & 3)`:
    /// the address drops the immediate's low two bits and the check does not.
    /// With `room = 2^47 - (base mod 2^47)`, the address stays in the base's
    /// half, and does not wrap, exactly when `o - (imm & 3) < room`. A negative
    /// immediate gives offsets above every limit.
    fn smem_buffer_end(
        &self,
        writer: &mut Writer,
        base_address: u32,
        byte_limit: u32,
        immediate: i32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let constant = |bits: u64| {
            self.u64_constants
                .get(&bits)
                .copied()
                .ok_or(ShaderError::Unsupported {
                    offset,
                    what: "buffer address limit",
                })
        };
        let u64_type = self.u64_type;
        let in_half = writer.id();
        writer.op(
            OP_BITWISE_AND,
            &[
                u64_type,
                in_half,
                base_address,
                constant(VSHARP_HALF_LIMIT - 1)?,
            ],
        );
        let dropped = if immediate >= 0 { immediate & 3 } else { 0 };
        let room = writer.id();
        writer.op(
            OP_I_SUB,
            &[
                u64_type,
                room,
                constant(VSHARP_HALF_LIMIT + dropped as u64)?,
                in_half,
            ],
        );
        let cut = self.compare(writer, OP_U_LESS_THAN, room, byte_limit);
        let end = self.select(writer, u64_type, cut, room, byte_limit);
        let zero = constant(0)?;
        let bound = self.compare(writer, OP_I_NOT_EQUAL, base_address, zero);
        Ok(self.select(writer, u64_type, bound, end, zero))
    }

    /// `end` lowered to the offsets whose dword lies inside the root view of `size` bytes at
    /// `view_base`: the dword at checked offset `o` has the address `base + o - (imm & 3)`, so it
    /// fits exactly when `o < size - (base + 3 - view_base) + (imm & 3)`. No dword fits when
    /// `base` is below the view, or when `base + 3` is past the view or past the end of the
    /// address space.
    fn smem_view_limit(
        &self,
        writer: &mut Writer,
        end: u32,
        (view_base, size): (u32, u32),
        base_address: u32,
        immediate: i32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let constant = |bits: u64| {
            self.u64_constants
                .get(&bits)
                .copied()
                .ok_or(ShaderError::Unsupported {
                    offset,
                    what: "root view limit",
                })
        };
        let u64_type = self.u64_type;
        let dropped = if immediate >= 0 { immediate & 3 } else { 0 };
        let low = writer.id();
        writer.op(OP_IADD, &[u64_type, low, base_address, constant(3)?]);
        let reach = writer.id();
        writer.op(OP_I_SUB, &[u64_type, reach, low, view_base]);
        let span = writer.id();
        writer.op(OP_I_SUB, &[u64_type, span, size, reach]);
        let room = writer.id();
        writer.op(OP_IADD, &[u64_type, room, span, constant(dropped as u64)?]);
        let unwrapped = self.compare(writer, OP_U_GREATER_THAN_EQUAL, low, base_address);
        let above = self.compare(writer, OP_U_GREATER_THAN_EQUAL, base_address, view_base);
        let below = self.compare(writer, OP_U_LESS_THAN, reach, size);
        let any = self.logical_and(writer, unwrapped, above);
        let any = self.logical_and(writer, any, below);
        let room = self.select(writer, u64_type, any, room, constant(0)?);
        let cut = self.compare(writer, OP_U_LESS_THAN, room, end);
        Ok(self.select(writer, u64_type, cut, room, end))
    }

    pub(in crate::spirv::emit_stage) fn smem_buffer_load(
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
        let size_reg = base.checked_add(2).ok_or(ShaderError::Unsupported {
            offset,
            what: "buffer size",
        })?;
        let size = self.read_scalar_u32(
            defined,
            inst,
            size_reg,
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
        let function = if self.is_wait_load() {
            self.buffer_atomic_load
        } else {
            self.buffer_load
        }
        .ok_or(ShaderError::Unsupported {
            offset,
            what: "buffer load helper",
        })?;
        let mut end = self.smem_buffer_end(writer, base_address, byte_limit, *smem, offset)?;
        if let Some(view) = self.root_view(writer, offset)? {
            end = self.smem_view_limit(writer, end, view, base_address, *smem, offset)?;
        }
        // Scalar `s_buffer_load_dword*` ignores EXEC on RDNA2 hardware, so it
        // must execute normally even when EXEC is 0 at this site. Only gate
        // `end` to 0 when words 0..2 of the V# or `soffset` came from a
        // `v_readfirstlane_b32` whose own EXEC could be zero, using the EXEC
        // value of that `v_readfirstlane_b32` site.
        if self.uses_exec && self.uses_subgroup_ballot {
            let mut sites: Vec<(Value, Option<Value>)> = Vec::new();
            let mut record = |val: Value| {
                if let Some(&RfExecOrigin::Site(lo, hi)) = self.rf_exec_origins.get(&val)
                    && !sites.contains(&(lo, hi))
                {
                    sites.push((lo, hi));
                }
            };
            for i in 0..3u8 {
                if let Some(code) = base.checked_add(i)
                    && let Some(val) = inst.read(Reg::S(code))
                {
                    record(val);
                }
            }
            if let Operand::Scalar { code, .. } = *soffset
                && code != crate::gfx10::NULL
                && let Some(val) = inst.read(Reg::S(code))
            {
                record(val);
            }
            let mut gate: Option<u32> = None;
            for (lo, hi) in sites {
                let hi_ok = !self.split_wave64_exec || hi.is_some_and(|h| defined.contains(&h));
                if defined.contains(&lo) && hi_ok {
                    let exec_bool = self.exec_lane_bool_values(writer, lo, hi, offset)?;
                    let site_gate = self.wave_any_active_for_exec(
                        writer,
                        Some(lo),
                        hi,
                        exec_bool,
                        offset,
                    )?;
                    gate = Some(match gate {
                        None => site_gate,
                        Some(prev) => self.logical_and(writer, prev, site_gate),
                    });
                }
            }
            if let Some(gate) = gate {
                let zero =
                    *self
                        .u64_constants
                        .get(&0)
                        .ok_or(ShaderError::Unsupported {
                            offset,
                            what: "buffer address limit",
                        })?;
                end = self.select(writer, self.u64_type, gate, end, zero);
            }
        }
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
                &[self.u32_type, loaded, function, address, at, end],
            );
            let (_, value) = inst.writes[i as usize];
            self.copy_value(writer, value, loaded, Ty::U32, offset)?;
            defined.insert(value);
            if i + 1 < dwords {
                let next = writer.id();
                writer.op(OP_IADD, &[self.u64_type, next, address, four64]);
                address = next;
            }
        }
        Ok(())
    }
}
