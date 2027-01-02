//! MUBUF bounds checking and instruction lowering.
use super::*;

impl StageEmit<'_> {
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
    pub(in crate::spirv::emit_stage) fn mubuf_bounds(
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
        let helper = self
            .mubuf_bounds_fn
            .ok_or(ShaderError::Malformed("mubuf bounds helper missing"))?;
        let soff = match soffset64 {
            Some(id) => id,
            None => *self.u64_constants.get(&0).ok_or(ShaderError::Unsupported {
                offset,
                what: "buffer offset",
            })?,
        };
        let in_bounds = writer.id();
        writer.op(
            OP_FUNCTION_CALL,
            &[
                self.bool_type,
                in_bounds,
                helper,
                size,
                word3,
                stride,
                vindex64,
                in_elem_off64,
                byte_off64,
                address,
                base_address,
                access,
                soff,
            ],
        );
        Ok(in_bounds)
    }

    pub(in crate::spirv::emit_stage) fn mubuf_inst(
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
        let align_bytes = match typed {
            Some((_, row)) => {
                if row.texel_bytes() < 4 {
                    1
                } else {
                    row.component_align_bytes()
                }
            }
            None => {
                if op.is_byte_addressed() {
                    1
                } else {
                    4
                }
            }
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
            align_bytes,
            soffset_slot,
            offset,
        )?;
        let size_reg = rsrc.checked_add(2).ok_or(ShaderError::Unsupported {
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
        let word3_reg = rsrc.checked_add(3).ok_or(ShaderError::Unsupported {
            offset,
            what: "buffer descriptor",
        })?;
        let word3 = self.read_scalar_u32(
            defined,
            inst,
            word3_reg,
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
        // A compile-time constant word 3 with nonzero TYPE (bits 31:30, e.g. a
        // T# descriptor) is always unbound; fold `in_bounds` to false without
        // calling `mubuf_bounds_helper`.
        let const_w3 = inst
            .read(Reg::S(word3_reg))
            .and_then(|val| self.scalar_const_u32.get(&val).copied());
        let in_bounds = if const_w3.is_some_and(|bits| bits >= 0x4000_0000) {
            self.false_id
        } else {
            self.mubuf_bounds(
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
            )?
        };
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
        let allowed = if side_effect {
            allowed
        } else {
            self.within_root_view(writer, allowed, address, access, offset)?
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
        let wait_load = self.is_wait_load();
        match op {
            MubufOp::LoadDwords(dwords) => {
                if (2..=4).contains(&dwords) {
                    let w_idx = (dwords - 2) as usize;
                    let function = if wait_load {
                        self.guarded_atomic_load_x[w_idx]
                    } else {
                        self.guarded_load_x[w_idx]
                    }
                    .ok_or(ShaderError::Unsupported {
                        offset,
                        what: "buffer load helper",
                    })?;
                    let vec_ty = self.guarded_vec_type(dwords, offset)?;
                    let loaded = writer.id();
                    writer.op(
                        OP_FUNCTION_CALL,
                        &[vec_ty, loaded, function, address, allowed],
                    );
                    for i in 0..dwords as usize {
                        let (_, value) = inst.writes[i];
                        let dst = self.slot(value, offset)?;
                        let target = if self.uses_exec { writer.id() } else { dst };
                        writer.op(
                            OP_COMPOSITE_EXTRACT,
                            &[self.u32_type, target, loaded, i as u32],
                        );
                        self.finish_vector_pc_safe(writer, defined, inst, value, target, Ty::U32)?;
                    }
                } else {
                    let four = self.constant(Ty::U32, 4, offset)?;
                    let four64 = writer.id();
                    writer.op(OP_U_CONVERT, &[self.u64_type, four64, four]);
                    let mut address = address;
                    let function = if wait_load {
                        self.guarded_atomic_load
                    } else {
                        self.guarded_load
                    }
                    .ok_or(ShaderError::Unsupported {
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
            }
            MubufOp::LoadSubword(kind) => {
                let (_, value) = inst.writes[0];
                self.emit_phys_subword_load(
                    writer, defined, inst, value, address, kind, allowed, wait_load, offset,
                )?;
            }
            MubufOp::LoadSubwordD16 { kind, high } => {
                let Some(Operand::Vector { reg: data_reg, .. }) = *data else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "load destination",
                    });
                };
                let loads = if wait_load {
                    &self.phys_wait_subword_loads
                } else {
                    &self.phys_subword_loads
                };
                let function = loads[kind.index()].ok_or(ShaderError::Unsupported {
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
                    self.copy_value(writer, value, combined, Ty::U32, offset)?;
                }
                self.finish_vector_pc_safe(writer, defined, inst, value, combined, Ty::U32)?;
            }
            MubufOp::StoreDwords(dwords) => {
                let Some(Operand::Vector { reg, .. }) = data else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: "store data",
                    });
                };
                if (2..=4).contains(&dwords) {
                    let function = self.guarded_store_x[(dwords - 2) as usize].ok_or(
                        ShaderError::Unsupported {
                            offset,
                            what: "buffer store helper",
                        },
                    )?;
                    let out = writer.id();
                    let mut ops = Vec::with_capacity(4 + dwords as usize);
                    ops.extend_from_slice(&[self.void_type, out, function, address]);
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
                            false,
                            "store value",
                            offset,
                        )?;
                        ops.push(stored);
                    }
                    ops.push(allowed);
                    writer.op(OP_FUNCTION_CALL, &ops);
                } else {
                    let four = self.constant(Ty::U32, 4, offset)?;
                    let four64 = writer.id();
                    writer.op(OP_U_CONVERT, &[self.u64_type, four64, four]);
                    let mut address = address;
                    let function = self.guarded_store.ok_or(ShaderError::Unsupported {
                        offset,
                        what: "buffer store helper",
                    })?;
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
}
