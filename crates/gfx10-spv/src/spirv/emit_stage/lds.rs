//! The LDS instruction arms: the `ds_*` dword load/store and atomic forms,
//! `ds_read/write_addtid_b32`, `ds_nop` and `s_barrier` (RFC 0007).
use super::*;

impl StageEmit<'_> {
    /// Guarded LDS range check: ensures `[index, index + dwords)` is within
    /// `[0, lds_dwords)` and `EXEC` is active. Returns `(safe_base_index, allowed)`.
    fn lds_range_guard(
        &self,
        writer: &mut Writer,
        index: u32,
        dwords: u32,
        max_start: u32,
        guard: Option<u32>,
    ) -> (u32, u32) {
        let in_range = writer.id();
        if dwords == 1 {
            writer.op(
                OP_U_LESS_THAN,
                &[self.bool_type, in_range, index, max_start],
            );
        } else {
            writer.op(
                OP_U_LESS_THAN_EQUAL,
                &[self.bool_type, in_range, index, max_start],
            );
        }
        let allowed = match guard {
            Some(mask) => {
                let id = writer.id();
                writer.op(OP_LOGICAL_AND, &[self.bool_type, id, in_range, mask]);
                id
            }
            None => in_range,
        };
        let at = writer.id();
        writer.op(OP_SELECT, &[self.u32_type, at, allowed, index, self.zero]);
        (at, allowed)
    }

    /// One LDS index's guard: the bound check combined with the EXEC in force,
    /// and a safe array index. `%at` keeps every access chain inside the array
    /// even when the guard fails; the access itself is in the helper
    /// (RFC 0007 section 5.3).
    fn lds_guard(
        &self,
        writer: &mut Writer,
        index: u32,
        bound: u32,
        guard: Option<u32>,
    ) -> (u32, u32) {
        self.lds_range_guard(writer, index, 1, bound, guard)
    }

    fn write_lds_loaded_u32(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        value: Value,
        function: u32,
        args: &[u32],
        offset: usize,
    ) -> Result<(), ShaderError> {
        let ty = self.ty(value);
        let slot = self.slot(value, offset)?;
        // A helper has to define a u32; the destination slot is written
        // directly only on the lane-local path.
        let target = if self.uses_exec || ty != Ty::U32 {
            writer.id()
        } else {
            slot
        };
        let mut operands = Vec::with_capacity(3 + args.len());
        operands.extend([self.u32_type, target, function]);
        operands.extend_from_slice(args);
        writer.op(OP_FUNCTION_CALL, &operands);
        if !self.uses_exec && ty != Ty::U32 {
            self.put(writer, slot, target, Ty::U32, ty);
        }
        // On the unconditional path the helper or `put` has already
        // defined the destination; `finish_vector_pc_safe` only masks the write
        // when EXEC is modelled.
        let loaded = if self.uses_exec {
            self.coerce(writer, target, Ty::U32, ty)
        } else {
            target
        };
        self.finish_vector_pc_safe(writer, defined, inst, value, loaded, ty)
    }

    /// Perform one guarded LDS dword (or multi-dword `b64`/`b96`/`b128`) load
    /// or store through the S7a helper. `data_index` selects the operand
    /// (`0` for single, `0/1` for a pair).
    #[allow(clippy::too_many_arguments)]
    fn lds_dwords_access(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        index: u32,
        bound: u32,
        guard: Option<u32>,
        store: bool,
        dwords: u32,
        data_index: usize,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let Fields::Ds { data, .. } = &inst.fields else {
            return Err(ShaderError::Unsupported {
                offset,
                what: inst.name(),
            });
        };
        let max_start = if dwords == 1 {
            bound
        } else {
            let max_idx = self
                .lds_dwords
                .checked_sub(dwords)
                .ok_or(ShaderError::Unsupported {
                    offset,
                    what: "lds offset",
                })?;
            self.constant(Ty::U32, max_idx, offset)?
        };
        let (base_at, allowed) = self.lds_range_guard(writer, index, dwords, max_start, guard);
        let read_vec_word = |writer: &mut Writer,
                             defined: &std::collections::HashSet<Value>,
                             reg: u8,
                             w: u32|
         -> Result<u32, ShaderError> {
            let word_reg = reg.checked_add(w as u8).ok_or(ShaderError::Unsupported {
                offset,
                what: "store value",
            })?;
            let value = inst
                .read(Reg::V(word_reg))
                .ok_or(ShaderError::Unsupported {
                    offset,
                    what: "store value",
                })?;
            if !defined.contains(&value) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "store value is not defined",
                });
            }
            if self.ty(value) == Ty::Bool {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "raw mask read",
                });
            }
            let stored = self.slot(value, offset)?;
            Ok(self.coerce(writer, stored, self.ty(value), Ty::U32))
        };
        let mut at = base_at;
        for w in 0..dwords {
            if store {
                let Some(Operand::Vector { reg, .. }) = data.get(data_index) else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "store data",
                    });
                };
                let stored = read_vec_word(writer, defined, *reg, w)?;
                let function = self.lds_store.ok_or(ShaderError::Unsupported {
                    offset,
                    what: "lds store helper",
                })?;
                let out = writer.id();
                writer.op(
                    OP_FUNCTION_CALL,
                    &[self.void_type, out, function, at, stored, allowed],
                );
            } else {
                let write_idx = data_index * (dwords as usize) + (w as usize);
                let Some(&(_, value)) = inst.writes.get(write_idx) else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "load result",
                    });
                };
                let function = self.lds_load.ok_or(ShaderError::Unsupported {
                    offset,
                    what: "lds load helper",
                })?;
                self.write_lds_loaded_u32(
                    writer,
                    defined,
                    inst,
                    value,
                    function,
                    &[at, allowed],
                    offset,
                )?;
            }
            if w + 1 < dwords {
                let next = writer.id();
                writer.op(OP_IADD, &[self.u32_type, next, at, self.one]);
                at = next;
            }
        }
        Ok(())
    }

    /// One dword LDS atomic through its guarded helper. GFX10's compare-store
    /// order is `(cmp, swap)` = `(DATA0, DATA1)`, so the helper's `Value`
    /// parameter is DATA1 and its `Comparator` parameter is DATA0. The
    /// no-return forms discard the helper's old value; the return forms write
    /// it through `finish_vector` so a masked-off lane keeps its destination.
    fn lds_atomic_call(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        atomic: LdsAtomic,
        at: u32,
        allowed: u32,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let Fields::Ds { data, .. } = &inst.fields else {
            return Err(ShaderError::Unsupported {
                offset,
                what: inst.name(),
            });
        };
        let mut operand = |index: usize| -> Result<u32, ShaderError> {
            let Some(Operand::Vector { reg, .. }) = data.get(index) else {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "atomic data",
                });
            };
            let value = inst.read(Reg::V(*reg)).ok_or(ShaderError::Unsupported {
                offset,
                what: "atomic data",
            })?;
            if !defined.contains(&value) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "atomic data is not defined",
                });
            }
            if self.ty(value) == Ty::Bool {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "raw mask read",
                });
            }
            let id = self.slot(value, offset)?;
            Ok(self.coerce(writer, id, self.ty(value), Ty::U32))
        };
        // `value` is DATA1 for the compare-store, DATA0 otherwise.
        let value = operand(usize::from(atomic.compare_exchange))?;
        let compare = atomic.compare_exchange.then(|| operand(0)).transpose()?;
        let (function, _ty) =
            self.lds_atomic_fns
                .get(&atomic)
                .copied()
                .ok_or(ShaderError::Unsupported {
                    offset,
                    what: "lds atomic helper",
                })?;
        // A no-return form has no destination: the old value the helper
        // returns is discarded, exactly as the console's `_rtn`-less form.
        let written = inst.writes.first().copied();
        let ty = written.map(|(_, value)| self.ty(value));
        let slot = written
            .map(|(_, value)| self.slot(value, offset))
            .transpose()?;
        let direct = !self.uses_exec && ty == Some(Ty::U32);
        let result = match (direct, slot) {
            (true, Some(slot)) => slot,
            _ => writer.id(),
        };
        let mut operands = vec![self.u32_type, result, function, at, value];
        if let Some(compare) = compare {
            operands.push(compare);
        }
        operands.push(allowed);
        writer.op(OP_FUNCTION_CALL, &operands);
        if let (Some((_, written)), Some(ty), Some(slot)) = (written, ty, slot) {
            if !direct {
                if !self.uses_exec && ty != Ty::U32 {
                    self.put(writer, slot, result, Ty::U32, ty);
                }
                let returned = if self.uses_exec {
                    self.coerce(writer, result, Ty::U32, ty)
                } else {
                    result
                };
                self.finish_vector(writer, defined, inst, written, returned, ty)?;
            } else {
                // The helper wrote the destination slot directly.
                self.finish_vector(writer, defined, inst, written, result, ty)?;
            }
        }
        Ok(())
    }

    pub(super) fn lds_inst(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        if !matches!(self.stage, Stage::Compute | Stage::Mesh) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "lds in non-compute stage",
            });
        }
        let name = inst.name();
        let access = lds_access(name).expect("checked");
        let Fields::Ds {
            addr,
            offset0,
            offset1,
            gds,
            ..
        } = &inst.fields
        else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        if *gds {
            return Err(ShaderError::Unsupported {
                offset,
                what: "gds",
            });
        }
        let lds = self.lds.ok_or(ShaderError::Unsupported {
            offset,
            what: "lds array",
        })?;
        let Some(Operand::Vector { reg, .. }) = addr else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "lds address",
            });
        };
        let address_value = inst.read(Reg::V(*reg)).ok_or(ShaderError::Unsupported {
            offset,
            what: "lds address",
        })?;
        if !defined.contains(&address_value) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "lds address is not defined",
            });
        }
        if self.ty(address_value) == Ty::Bool {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask read",
            });
        }
        let address = self.slot(address_value, offset)?;
        let type_of_address = self.ty(address_value);
        let address = self.coerce(writer, address, type_of_address, Ty::U32);

        // A static offset that can never be in range is a program bug,
        // not a guard that always fails (RFC 0007 section 5.3).
        let single_byte = u32::from(*offset1) << 8 | u32::from(*offset0);
        let pair_offsets = [
            u32::from(*offset0) * access.stride,
            u32::from(*offset1) * access.stride,
        ];
        let static_out = match access.kind {
            LdsKind::Dwords(dwords) if access.pair => pair_offsets
                .iter()
                .any(|&i| i.saturating_add(dwords) > self.lds_dwords),
            LdsKind::Dwords(dwords) => (single_byte >> 2).saturating_add(dwords) > self.lds_dwords,
            LdsKind::Subword(sub) => single_byte.saturating_add(sub.bytes()) > self.lds_dwords * 4,
            LdsKind::Atomic(_) => single_byte >> 2 >= self.lds_dwords,
        };
        if static_out {
            return Err(ShaderError::Unsupported {
                offset,
                what: "lds offset",
            });
        }

        let two = self.constant(Ty::U32, 2, offset)?;
        let guard = self.memory_guard(writer, defined, inst)?;
        if let LdsKind::Subword(sub) = access.kind {
            let (byte_addr, no_wrap) = if single_byte != 0 {
                let addend = self.constant(Ty::U32, single_byte, offset)?;
                let sum = writer.id();
                writer.op(OP_IADD, &[self.u32_type, sum, address, addend]);
                // Unsigned 32-bit `address + single_byte` does not wrap iff
                // `sum >= address` (algebraically `address <= u32::MAX - single_byte`),
                // preventing near-`u32::MAX` dynamic addresses from wrapping into LDS.
                let no_wrap = writer.id();
                writer.op(
                    OP_U_GREATER_THAN_EQUAL,
                    &[self.bool_type, no_wrap, sum, address],
                );
                (sum, Some(no_wrap))
            } else {
                (address, None)
            };
            let max_byte =
                (self.lds_dwords * 4)
                    .checked_sub(sub.bytes())
                    .ok_or(ShaderError::Unsupported {
                        offset,
                        what: "lds offset",
                    })?;
            let max_byte_c = self.constant(Ty::U32, max_byte, offset)?;
            let in_range = writer.id();
            writer.op(
                OP_U_LESS_THAN_EQUAL,
                &[self.bool_type, in_range, byte_addr, max_byte_c],
            );
            let access_guard = match (guard, no_wrap) {
                (Some(mask), Some(ok)) => {
                    let id = writer.id();
                    writer.op(OP_LOGICAL_AND, &[self.bool_type, id, mask, ok]);
                    Some(id)
                }
                (Some(mask), None) => Some(mask),
                (None, Some(ok)) => Some(ok),
                (None, None) => None,
            };
            let allowed = match access_guard {
                Some(mask) => {
                    let id = writer.id();
                    writer.op(OP_LOGICAL_AND, &[self.bool_type, id, in_range, mask]);
                    id
                }
                None => in_range,
            };
            let word_raw = writer.id();
            writer.op(
                OP_SHIFT_RIGHT_LOGICAL,
                &[self.u32_type, word_raw, byte_addr, two],
            );
            let word_idx = writer.id();
            writer.op(
                OP_SELECT,
                &[self.u32_type, word_idx, allowed, word_raw, self.zero],
            );
            let three = self.constant(Ty::U32, 3, offset)?;
            let byte_in_word = writer.id();
            writer.op(
                OP_BITWISE_AND,
                &[self.u32_type, byte_in_word, byte_addr, three],
            );
            if access.store {
                let Fields::Ds { data, .. } = &inst.fields else {
                    return Err(ShaderError::Unsupported { offset, what: name });
                };
                let Some(Operand::Vector { reg, .. }) = data.first() else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "store data",
                    });
                };
                let value = inst.read(Reg::V(*reg)).ok_or(ShaderError::Unsupported {
                    offset,
                    what: "store value",
                })?;
                if !defined.contains(&value) {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "store value is not defined",
                    });
                }
                if self.ty(value) == Ty::Bool {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "raw mask read",
                    });
                }
                let stored = self.slot(value, offset)?;
                let stored = self.coerce(writer, stored, self.ty(value), Ty::U32);
                let stored = match access.d16_high {
                    Some(high) => self.shift_half(writer, stored, high, offset)?,
                    None => stored,
                };
                let function = self.lds_subword_stores[usize::from(sub.is_16bit())].ok_or(
                    ShaderError::Unsupported {
                        offset,
                        what: "lds subword store helper",
                    },
                )?;
                let out = writer.id();
                writer.op(
                    OP_FUNCTION_CALL,
                    &[
                        self.void_type,
                        out,
                        function,
                        word_idx,
                        byte_in_word,
                        stored,
                        allowed,
                    ],
                );
            } else {
                let Some(&(dst_reg, value)) = inst.writes.first() else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "load result",
                    });
                };
                let function =
                    self.lds_subword_loads[sub.index()].ok_or(ShaderError::Unsupported {
                        offset,
                        what: "lds subword load helper",
                    })?;
                if let Some(high) = access.d16_high {
                    let Reg::V(dst_vgpr) = dst_reg else {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: "load result",
                        });
                    };
                    let loaded = writer.id();
                    writer.op(
                        OP_FUNCTION_CALL,
                        &[
                            self.u32_type,
                            loaded,
                            function,
                            word_idx,
                            byte_in_word,
                            allowed,
                        ],
                    );
                    let old =
                        self.old_dst_for_half(writer, defined, inst, dst_vgpr, value, high)?;
                    let half = self.mask16(writer, loaded, offset)?;
                    let combined = self.insert_half(writer, old, half, high, offset)?;
                    let ty = self.ty(value);
                    if !self.uses_exec {
                        let dst = self.slot(value, offset)?;
                        self.put(writer, dst, combined, Ty::U32, ty);
                    }
                    let final_val = if self.uses_exec {
                        self.coerce(writer, combined, Ty::U32, ty)
                    } else {
                        combined
                    };
                    self.finish_vector(writer, defined, inst, value, final_val, ty)?;
                } else {
                    self.write_lds_loaded_u32(
                        writer,
                        defined,
                        inst,
                        value,
                        function,
                        &[word_idx, byte_in_word, allowed],
                        offset,
                    )?;
                }
            }
            return Ok(());
        }

        // The pair forms shift once and add each element offset after
        // the shift; the single-address form adds its byte immediate
        // before the shift, because the immediate is a byte offset.
        let pair_base = if access.pair {
            let id = writer.id();
            writer.op(OP_SHIFT_RIGHT_LOGICAL, &[self.u32_type, id, address, two]);
            Some(id)
        } else {
            None
        };
        for i in 0..2usize {
            if i == 1 && !access.pair {
                break;
            }
            let (index, access_guard) = match pair_base {
                Some(base) => {
                    let addend = self.constant(Ty::U32, pair_offsets[i], offset)?;
                    let id = writer.id();
                    writer.op(OP_IADD, &[self.u32_type, id, base, addend]);
                    (id, guard)
                }
                None => {
                    let addend = self.constant(Ty::U32, single_byte, offset)?;
                    let sum = writer.id();
                    writer.op(OP_IADD, &[self.u32_type, sum, address, addend]);
                    let id = writer.id();
                    writer.op(OP_SHIFT_RIGHT_LOGICAL, &[self.u32_type, id, sum, two]);
                    let access_guard = if single_byte != 0 {
                        // Unsigned 32-bit `address + single_byte` does not wrap iff
                        // `sum >= address` (algebraically `address <= u32::MAX - single_byte`).
                        let no_wrap = writer.id();
                        writer.op(
                            OP_U_GREATER_THAN_EQUAL,
                            &[self.bool_type, no_wrap, sum, address],
                        );
                        match guard {
                            Some(mask) => {
                                let combined = writer.id();
                                writer
                                    .op(OP_LOGICAL_AND, &[self.bool_type, combined, mask, no_wrap]);
                                Some(combined)
                            }
                            None => Some(no_wrap),
                        }
                    } else {
                        guard
                    };
                    (id, access_guard)
                }
            };
            match access.kind {
                LdsKind::Atomic(atomic) => {
                    // The atomic sits inside its guard: a masked-off or
                    // out-of-range lane performs no atomic at all
                    // (RFC 0007 section 5.5).
                    let (at, allowed) = self.lds_guard(writer, index, lds.bound, access_guard);
                    self.lds_atomic_call(writer, defined, inst, atomic, at, allowed)?;
                }
                LdsKind::Dwords(dwords) => {
                    self.lds_dwords_access(
                        writer,
                        defined,
                        inst,
                        index,
                        lds.bound,
                        access_guard,
                        access.store,
                        dwords,
                        i,
                    )?;
                }
                LdsKind::Subword(_) => unreachable!(),
            }
        }
        Ok(())
    }

    pub(super) fn lds_inc_dec(&self, inst: &Inst) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        if !matches!(self.stage, Stage::Compute | Stage::Mesh) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "lds in non-compute stage",
            });
        }
        let name = inst.name();
        // RFC 0007 sections 3.1 and 7.1: DATA is a wrap limit, not a
        // step. An increment whose old value is at least DATA stores
        // 0, and a decrement whose old value is 0 or greater than DATA
        // stores DATA; `OpAtomicIAdd`/`OpAtomicISub` with 1 would
        // store old+1/old-1 instead, and a compare-exchange loop is a
        // different, non-lock-free instruction. Refused by name.
        return Err(ShaderError::Unsupported { offset, what: name });
    }

    pub(super) fn lds_addtid_inst(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        if !matches!(self.stage, Stage::Compute | Stage::Mesh) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "lds in non-compute stage",
            });
        }
        let name = inst.name();
        let store = lds_addtid(name).expect("checked");
        let Fields::Ds {
            offset0,
            offset1,
            gds,
            ..
        } = &inst.fields
        else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        if *gds {
            return Err(ShaderError::Unsupported {
                offset,
                what: "gds",
            });
        }
        let lds = self.lds.ok_or(ShaderError::Unsupported {
            offset,
            what: "lds array",
        })?;
        // RFC 0007 section 5.3: the byte address is
        // `M0 + 4 * lane + immediate`; M0 is a scalar byte address
        // written by `s_mov_b32 m0, ...`, not a per-lane value.
        let m0_value = inst
            .read(Reg::S(crate::ir::M0))
            .ok_or(ShaderError::Unsupported { offset, what: "m0" })?;
        if !defined.contains(&m0_value) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "m0 is not defined",
            });
        }
        if self.ty(m0_value) == Ty::Bool {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask read",
            });
        }
        let m0 = self.slot(m0_value, offset)?;
        let m0 = self.coerce(writer, m0, self.ty(m0_value), Ty::U32);
        let lane = self.subgroup_lane_id(writer, offset)?;
        let two = self.constant(Ty::U32, 2, offset)?;
        let lane_bytes = writer.id();
        writer.op(
            OP_SHIFT_LEFT_LOGICAL,
            &[self.u32_type, lane_bytes, lane, two],
        );
        let base = writer.id();
        writer.op(OP_IADD, &[self.u32_type, base, m0, lane_bytes]);
        let base_no_wrap = writer.id();
        writer.op(
            OP_U_GREATER_THAN_EQUAL,
            &[self.bool_type, base_no_wrap, base, m0],
        );
        let single_byte = u32::from(*offset1) << 8 | u32::from(*offset0);
        if single_byte >> 2 >= self.lds_dwords {
            return Err(ShaderError::Unsupported {
                offset,
                what: "lds offset",
            });
        }
        let addend = self.constant(Ty::U32, single_byte, offset)?;
        let sum = writer.id();
        writer.op(OP_IADD, &[self.u32_type, sum, base, addend]);
        let no_wrap = if single_byte != 0 {
            let sum_no_wrap = writer.id();
            writer.op(
                OP_U_GREATER_THAN_EQUAL,
                &[self.bool_type, sum_no_wrap, sum, base],
            );
            let combined = writer.id();
            writer.op(
                OP_LOGICAL_AND,
                &[self.bool_type, combined, base_no_wrap, sum_no_wrap],
            );
            combined
        } else {
            base_no_wrap
        };
        let index = writer.id();
        writer.op(OP_SHIFT_RIGHT_LOGICAL, &[self.u32_type, index, sum, two]);
        let guard = match self.memory_guard(writer, defined, inst)? {
            Some(mask) => {
                let combined = writer.id();
                writer.op(OP_LOGICAL_AND, &[self.bool_type, combined, mask, no_wrap]);
                Some(combined)
            }
            None => Some(no_wrap),
        };
        self.lds_dwords_access(writer, defined, inst, index, lds.bound, guard, store, 1, 0)?;
        Ok(())
    }

    /// `ds_nop` is a no-op instruction in compute shaders.
    pub(super) fn lds_nop(&self, inst: &Inst) -> Result<(), ShaderError> {
        if !matches!(self.stage, Stage::Compute | Stage::Mesh) {
            return Err(ShaderError::Unsupported {
                offset: inst.machine.offset,
                what: "lds in non-compute stage",
            });
        }
        Ok(())
    }

    pub(super) fn lds_barrier(
        &self,
        writer: &mut Writer,
        inst: &Inst,
        site: (usize, usize),
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        if !matches!(self.stage, Stage::Compute | Stage::Mesh) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "barrier in non-compute stage",
            });
        }
        // RFC 0007 section 5.6: in place, both scopes Workgroup and
        // AcquireRelease|WorkgroupMemory. No block, phi or helper.
        let scope = self.constant(Ty::U32, SCOPE_WORKGROUP, offset)?;
        // A barrier that waited for vector stores publishes buffer and image
        // writes, at Device scope, as well as LDS.
        let after_store_wait = prev_non_lgkm_wait(&self.program.blocks[site.0].insts, site.1)
            .is_some_and(|(_, prev)| prev.name() == "s_waitcnt_vscnt");
        let (memory, semantics) = if after_store_wait {
            (
                SCOPE_DEVICE,
                MEMORY_SEMANTICS_WORKGROUP_AND_DEVICE_ACQUIRE_RELEASE,
            )
        } else {
            (SCOPE_WORKGROUP, MEMORY_SEMANTICS_WORKGROUP_ACQUIRE_RELEASE)
        };
        let memory = self.constant(Ty::U32, memory, offset)?;
        let semantics = self.constant(Ty::U32, semantics, offset)?;
        writer.op(OP_CONTROL_BARRIER, &[scope, memory, semantics]);
        Ok(())
    }

    /// `s_waitcnt` / `s_waitcnt_lgkmcnt` waiting on `lgkmcnt` (< 63) where an
    /// LDS write or atomic can reach this wait without an intervening
    /// effective `s_barrier` or earlier emitted wait barrier: emit a
    /// subgroup-scoped `WorkgroupMemory` acquire-release control barrier so
    /// intra-wave LDS writes/atomics and reads are ordered under Vulkan.
    ///
    /// GFX10 control flow in `gfx10-spv` is wave-uniform (lane divergence uses
    /// `EXEC` predication, and `s_cbranch_{exec,vcc}{z,nz}` test a subgroup
    /// ballot; outlined helpers never split caller blocks), so every
    /// invocation in the subgroup reaches the barrier uniformly.
    pub(super) fn lds_wait_barrier(
        &self,
        writer: &mut Writer,
        inst: &Inst,
        site: (usize, usize),
    ) -> Result<(), ShaderError> {
        if !self.lds_wait_barriers.contains(&site) {
            return Ok(());
        }
        let offset = inst.machine.offset;
        let execution = self.constant(Ty::U32, SCOPE_SUBGROUP, offset)?;
        let memory = self.constant(Ty::U32, SCOPE_WORKGROUP, offset)?;
        let semantics =
            self.constant(Ty::U32, MEMORY_SEMANTICS_WORKGROUP_ACQUIRE_RELEASE, offset)?;
        writer.op(OP_CONTROL_BARRIER, &[execution, memory, semantics]);
        Ok(())
    }

    /// `s_waitcnt_vscnt`: earlier buffer and image writes are visible to other
    /// invocations before anything later, in every stage. A non-zero count gets
    /// the same full fence. Nothing is emitted before `s_endpgm`, which has
    /// nothing later to order, or before an `s_barrier` that carries the fence;
    /// a mesh program keeps it there, as its barrier may be emitted elsewhere.
    pub(super) fn store_fence(
        &self,
        writer: &mut Writer,
        inst: &Inst,
        site: (usize, usize),
    ) -> Result<(), ShaderError> {
        match next_non_lgkm_wait(&self.program.blocks[site.0].insts, site.1 + 1) {
            Some((_, next)) if next.name() == "s_endpgm" => return Ok(()),
            Some((_, next)) if next.name() == "s_barrier" && self.mesh.is_none() => return Ok(()),
            _ => {}
        }
        let offset = inst.machine.offset;
        let scope = self.constant(Ty::U32, SCOPE_DEVICE, offset)?;
        let semantics = self.constant(Ty::U32, MEMORY_SEMANTICS_DEVICE_ACQUIRE_RELEASE, offset)?;
        writer.op(OP_MEMORY_BARRIER, &[scope, semantics]);
        Ok(())
    }
}

/// Whether `inst` waits on the GFX10 `lgkmcnt` counter (`lgkmcnt < 63` for
/// combined `s_waitcnt`, or any non-trivial `s_waitcnt_lgkmcnt`).
pub(super) fn is_lgkm_wait(inst: &Inst) -> bool {
    match (inst.name(), &inst.fields) {
        ("s_waitcnt", Fields::Sopp { imm }) => (*imm >> 8) & 0x3F < 0x3F,
        (
            "s_waitcnt_lgkmcnt",
            Fields::Sop {
                src,
                imm: Some(imm),
                ..
            },
        ) => {
            !(matches!(
                src.first(),
                Some(Operand::Scalar { code, .. }) if *code == crate::gfx10::NULL
            ) && (*imm & 0x3F) == 0x3F)
        }
        ("s_waitcnt_lgkmcnt", _) => true,
        _ => false,
    }
}

/// First instruction at or after `start` that is not an `lgkmcnt` wait.
pub(super) fn next_non_lgkm_wait(insts: &[Inst], start: usize) -> Option<(usize, &Inst)> {
    insts
        .iter()
        .enumerate()
        .skip(start)
        .find(|(_, inst)| !is_lgkm_wait(inst))
}

/// Last instruction strictly before `end` that is not an `lgkmcnt` wait.
fn prev_non_lgkm_wait(insts: &[Inst], end: usize) -> Option<(usize, &Inst)> {
    insts[..end]
        .iter()
        .enumerate()
        .rev()
        .find(|(_, inst)| !is_lgkm_wait(inst))
}

/// Whether `inst` writes to or atomically modifies LDS.
fn is_lds_write_or_atomic(inst: &Inst) -> bool {
    let name = inst.name();
    lds_access(name).is_some_and(|access| access.store || access.atomic().is_some())
        || lds_addtid(name) == Some(true)
        || matches!(
            &inst.fields,
            Fields::Buffer { lds: true, .. } | Fields::Flat { lds: true, .. }
        )
        || name.starts_with("ds_inc_")
        || name.starts_with("ds_dec_")
}

/// Compute the set of `(block, inst)` sites where an `s_waitcnt` or
/// `s_waitcnt_lgkmcnt` waiting on `lgkmcnt < 63` must emit a subgroup-scoped
/// `WorkgroupMemory` acquire-release barrier because an LDS write or atomic
/// can reach it along a path with no intervening effective `s_barrier` (and no
/// earlier emitted wait barrier).
pub(super) fn compute_lds_wait_barriers(
    program: &Program,
    stage: Stage,
    lds_dwords: u32,
    mesh_late_arm: Option<(usize, usize)>,
) -> std::collections::HashSet<(usize, usize)> {
    let mut barriers = std::collections::HashSet::new();
    if !matches!(stage, Stage::Compute | Stage::Mesh) || lds_dwords == 0 {
        return barriers;
    }
    let has_write = program
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(is_lds_write_or_atomic);
    let has_wait = program
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(is_lgkm_wait);
    if !has_write || !has_wait {
        return barriers;
    }

    let can_skip = |bi: usize, ii: usize| -> bool {
        match next_non_lgkm_wait(&program.blocks[bi].insts, ii + 1) {
            Some((_, next)) if next.name() == "s_endpgm" => true,
            Some((next_ii, next))
                if next.name() == "s_barrier" && mesh_late_arm != Some((bi, next_ii)) =>
            {
                true
            }
            _ => false,
        }
    };
    let is_effective_barrier = |bi: usize, ii: usize, inst: &Inst| -> bool {
        inst.name() == "s_barrier" && mesh_late_arm != Some((bi, ii))
    };

    let n = program.blocks.len();
    let mut dirty_in = vec![false; n];
    let mut changed = true;
    while changed {
        changed = false;
        for bi in 0..n {
            let block = &program.blocks[bi];
            let mut dirty = dirty_in[bi];
            for (ii, inst) in block.insts.iter().enumerate() {
                if is_lds_write_or_atomic(inst) {
                    dirty = true;
                } else if is_effective_barrier(bi, ii, inst)
                    || (is_lgkm_wait(inst) && dirty && !can_skip(bi, ii))
                {
                    dirty = false;
                }
            }
            if dirty {
                for succ in block.exit.successors() {
                    if !dirty_in[succ] {
                        dirty_in[succ] = true;
                        changed = true;
                    }
                }
            }
        }
    }

    for (bi, block) in program.blocks.iter().enumerate() {
        let mut dirty = dirty_in[bi];
        for (ii, inst) in block.insts.iter().enumerate() {
            if is_lds_write_or_atomic(inst) {
                dirty = true;
            } else if is_effective_barrier(bi, ii, inst) {
                dirty = false;
            } else if is_lgkm_wait(inst) && dirty && !can_skip(bi, ii) {
                barriers.insert((bi, ii));
                dirty = false;
            }
        }
    }
    barriers
}
