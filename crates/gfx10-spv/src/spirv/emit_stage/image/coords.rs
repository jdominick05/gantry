//! Image coordinate, operand, resource-format, channel-write, and address helpers.
use super::*;

impl StageEmit<'_> {
    pub(super) fn read_sgpr_u32(
        &self,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        code: u8,
        what: &'static str,
        undefined: &'static str,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let value = inst
            .read(Reg::S(code))
            .ok_or(ShaderError::Unsupported { offset, what })?;
        if !defined.contains(&value) || self.scratch_undef_sgprs.contains(&value) {
            return Err(ShaderError::Unsupported {
                offset,
                what: undefined,
            });
        }
        if self.ty(value) == Ty::Bool {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask read",
            });
        }
        self.slot(value, offset)
    }

    /// #372 + #429: word 0 (slot) and word 1 (`SAMPLER_FLOAT_ONLY` in bit 0)
    /// of a static sampler's entry in the S# table (`sampler_table + 16 * index`,
    /// RFC 0008 section 5), loaded through a physical pointer like a table
    /// `s_load` reads it.
    pub(super) fn static_sampler_words(
        &self,
        writer: &mut Writer,
        member_index: usize,
        index: u32,
        offset: usize,
    ) -> Result<(u32, u32), ShaderError> {
        let &(lo, hi) = self
            .table_addr_parts
            .get(&member_index)
            .ok_or(ShaderError::Malformed(
                "static sampler missing push address",
            ))?;
        let lo = self.mask_dword(writer, lo, 0xFFFF_FFFC, offset)?;
        let base = self.pack_u64(writer, lo, hi);
        let step =
            *self
                .u64_constants
                .get(&(16 * u64::from(index)))
                .ok_or(ShaderError::Unsupported {
                    offset,
                    what: "static sampler offset",
                })?;
        let step_word1 = *self.u64_constants.get(&4).ok_or(ShaderError::Unsupported {
            offset,
            what: "static sampler offset",
        })?;
        let address = writer.id();
        writer.op(OP_IADD, &[self.u64_type, address, base, step]);
        let pointer = writer.id();
        writer.op(OP_CONVERT_U_TO_PTR, &[self.value_pointer, pointer, address]);
        let slot = writer.id();
        writer.op(OP_LOAD, &[self.u32_type, slot, pointer, 2, 4]);

        let address1 = writer.id();
        writer.op(OP_IADD, &[self.u64_type, address1, address, step_word1]);
        let pointer1 = writer.id();
        writer.op(
            OP_CONVERT_U_TO_PTR,
            &[self.value_pointer, pointer1, address1],
        );
        let word1 = writer.id();
        writer.op(OP_LOAD, &[self.u32_type, word1, pointer1, 2, 4]);
        Ok((slot, word1))
    }

    pub(super) fn read_vgpr(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        reg: u8,
        want: Ty,
        what: &'static str,
        undefined: &'static str,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let value = inst
            .read(Reg::V(reg))
            .ok_or(ShaderError::Unsupported { offset, what })?;
        if !defined.contains(&value) {
            return Err(ShaderError::Unsupported {
                offset,
                what: undefined,
            });
        }
        if self.ty(value) == Ty::Bool {
            return Err(ShaderError::Unsupported {
                offset,
                what: "raw mask read",
            });
        }
        let id = self.slot(value, offset)?;
        Ok(self.coerce(writer, id, self.ty(value), want))
    }

    pub(super) fn unpack_u32_list(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        regs: &[u8],
        count: u8,
        a16: bool,
        offset: usize,
    ) -> Result<Vec<u32>, ShaderError> {
        if !a16 {
            let mut out = Vec::with_capacity(usize::from(count));
            for &reg in &regs[..usize::from(count)] {
                out.push(self.image_coordinate(writer, defined, inst, reg, offset)?);
            }
            return Ok(out);
        }
        let mask = self.constant(Ty::U32, 0xFFFF, offset)?;
        let sixteen = (count >= 2)
            .then(|| self.constant(Ty::U32, 16, offset))
            .transpose()?;
        let mut unpacked_words = Vec::with_capacity(regs.len());
        for &reg in regs {
            unpacked_words.push(self.image_coordinate(writer, defined, inst, reg, offset)?);
        }
        let mut out = Vec::with_capacity(usize::from(count));
        for i in 0..usize::from(count) {
            let word = unpacked_words[i / 2];
            let shifted = if i % 2 == 1 {
                let s = writer.id();
                writer.op(
                    OP_SHIFT_RIGHT_LOGICAL,
                    &[self.u32_type, s, word, sixteen.expect("shift 16")],
                );
                s
            } else {
                word
            };
            let masked = writer.id();
            writer.op(OP_BITWISE_AND, &[self.u32_type, masked, shifted, mask]);
            out.push(masked);
        }
        Ok(out)
    }

    pub(super) fn unpack_f16_list(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        regs: &[u8],
        count: u8,
        offset: usize,
    ) -> Result<Vec<u32>, ShaderError> {
        let mut raw_words = Vec::with_capacity(regs.len());
        for &reg in regs {
            raw_words.push(self.image_coordinate(writer, defined, inst, reg, offset)?);
        }
        let mut out = Vec::with_capacity(usize::from(count));
        for i in 0..usize::from(count) {
            out.push(self.half_to_f32(writer, raw_words[i / 2], i % 2 == 1, offset)?);
        }
        Ok(out)
    }

    pub(super) fn ult_u32(&self, writer: &mut Writer, a: u32, b: u32) -> u32 {
        let id = writer.id();
        writer.op(OP_U_LESS_THAN, &[self.bool_type, id, a, b]);
        id
    }

    /// True iff `1 <= slot <= max_minus_one`, tested as unsigned
    /// `(slot - 1) < max_minus_one`.
    pub(super) fn slot_in_nonzero_range(
        &self,
        writer: &mut Writer,
        slot: u32,
        max_minus_one: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let sub = writer.id();
        writer.op(OP_I_SUB, &[self.u32_type, sub, slot, self.one]);
        let limit = self.constant(Ty::U32, max_minus_one, offset)?;
        Ok(self.ult_u32(writer, sub, limit))
    }

    /// True iff GFX10 T# word 3 has `TYPE` (bits 31:28) >= 8 (bit 31 set).
    /// Every texture descriptor written by the host sets `TYPE` in `8..=13`,
    /// whereas buffer descriptors and unwritten heap slots have bit 31 clear.
    pub(super) fn is_tsharp_word3(
        &self,
        writer: &mut Writer,
        word3: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let sign_bit = self.constant(Ty::U32, SIGN_BIT, offset)?;
        Ok(self.uge_u32(writer, word3, sign_bit))
    }

    pub(super) fn is_cube_array_word3(
        &self,
        writer: &mut Writer,
        word3: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let c28 = self.constant(Ty::U32, 28, offset)?;
        let c7 = self.constant(Ty::U32, 7, offset)?;
        let c5 = self.constant(Ty::U32, 5, offset)?;
        let shifted = writer.id();
        writer.op(
            OP_SHIFT_RIGHT_LOGICAL,
            &[self.u32_type, shifted, word3, c28],
        );
        let rsrc_type = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, rsrc_type, shifted, c7]);
        let is_arr = writer.id();
        writer.op(OP_I_EQUAL, &[self.bool_type, is_arr, rsrc_type, c5]);
        Ok(is_arr)
    }

    /// Whether `inst` executes with every relevant lane active so no extra
    /// EXEC gating on image descriptor slots is needed.
    pub(super) fn image_exec_is_all_active(&self, inst: &Inst) -> bool {
        if !self.uses_exec && !self.efem_entry_exec {
            return true;
        }
        if self.efem_entry_exec {
            return self.uses_exec
                && inst
                    .read(Reg::S(crate::ir::EXEC))
                    .is_some_and(|v| self.wqm.exact.contains(&v))
                && exec_is_all_active(
                    self.program,
                    inst,
                    self.uses_exec,
                    self.all_active,
                    self.hi_all_active,
                );
        }
        exec_is_all_active(
            self.program,
            inst,
            self.uses_exec,
            self.all_active,
            self.hi_all_active,
        )
    }

    /// Whether every dword of an image/sampler scalar descriptor operand is
    /// wave-uniform at `site`.
    pub(super) fn image_operand_is_uniform(
        &self,
        site: (usize, usize),
        inst: &Inst,
        operand: &Operand,
        is_sampler: bool,
    ) -> bool {
        match *operand {
            // #372 / #482: a static sampler's slot is loaded from the table, so
            // it is wave-uniform whatever the SGPR values are.
            Operand::Scalar { code, dwords: 4 }
                if is_sampler
                    && (self.static_sampler_sites.contains_key(&site)
                        || self.static_sampler_groups.contains_key(&code)) =>
            {
                true
            }
            Operand::Scalar { code, dwords } => (0..dwords).all(|i| {
                code.checked_add(i)
                    .and_then(|c| inst.read(Reg::S(c)))
                    .is_some_and(|value| !self.lane_varying.contains(&value))
            }),
            _ => false,
        }
    }

    /// Gate descriptor slot arguments on EXEC before calling an image helper:
    /// - When EXEC is provably all-ones (or exact all-active WQM in Fragment),
    ///   emit nothing extra.
    /// - When the descriptor(s) are wave-uniform and the module already has
    ///   subgroup ballot, gate with wave-uniform `wave_any_active_for_exec`
    ///   (which ORs across quads in Fragment for `Unsafe` masks so helper
    ///   lanes inside a covered quad keep their reads, while zeroing slots on
    ///   an empty wave).
    /// - For lane-local Fragment implicit-LOD with uniform descriptors, leave
    ///   the uniform slots untouched to preserve uniformity and quad
    ///   derivatives (no `v_readfirstlane` / ballot can taint the descriptor).
    /// - For Fragment implicit-LOD with lane-varying descriptors
    ///   (`HelperLanePolicy::Approximate`), gate with quad-uniform `quad_any`
    ///   so covered quads keep all 4 lanes together for implicit derivatives
    ///   while inactive quads never index a garbage descriptor.
    /// - Otherwise emit per-lane `OpSelect(exec, slot, 0)` (and on
    ///   `sampler_slot`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gate_image_slots(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        site: (usize, usize),
        rsrc: &Operand,
        sampler: Option<&Operand>,
        slot: u32,
        sampler_slot: Option<u32>,
        use_implicit: bool,
    ) -> Result<(u32, Option<u32>), ShaderError> {
        if self.image_exec_is_all_active(inst) {
            return Ok((slot, sampler_slot));
        }
        let Some(exec_bool) = self.memory_guard(writer, defined, inst)? else {
            return Ok((slot, sampler_slot));
        };
        let offset = inst.machine.offset;
        let uniform_desc = self.image_operand_is_uniform(site, inst, rsrc, false)
            && sampler.is_none_or(|s| self.image_operand_is_uniform(site, inst, s, true));
        let exec_lo = inst.read(Reg::S(crate::ir::EXEC));
        let exec_hi = self
            .program
            .wave64
            .then(|| inst.read(Reg::S(crate::ir::EXEC + 1)))
            .flatten();
        let gate = if uniform_desc {
            if self.uses_subgroup_ballot {
                Some(self.wave_any_active_for_exec(writer, exec_lo, exec_hi, exec_bool, offset)?)
            } else if use_implicit {
                None
            } else {
                Some(exec_bool)
            }
        } else if use_implicit && self.stage == Stage::Fragment {
            Some(self.quad_any(writer, exec_bool, offset)?)
        } else {
            Some(exec_bool)
        };
        let Some(gate) = gate else {
            return Ok((slot, sampler_slot));
        };
        let gated_slot = self.select(writer, self.u32_type, gate, slot, self.zero);
        let gated_sampler =
            sampler_slot.map(|s| self.select(writer, self.u32_type, gate, s, self.zero));
        Ok((gated_slot, gated_sampler))
    }
    /// One integer image coordinate. The IR's dwords are untyped, so a value
    /// the type table saw as f32 is reinterpreted rather than converted: a
    /// coordinate register is a bit pattern the ISA reads as an integer.
    pub(super) fn image_coordinate(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        reg: u8,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let value = inst.read(Reg::V(reg)).ok_or(ShaderError::Unsupported {
            offset,
            what: "image coordinate",
        })?;
        if !defined.contains(&value) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image coordinate is not defined",
            });
        }
        let id = self.slot(value, offset)?;
        Ok(self.coerce(writer, id, self.ty(value), Ty::U32))
    }

    /// Unpack 1D `(x)`, 1DArray `(x, slice)`, 2D `(x, y)`, 2DArray `(x, y, slice)`,
    /// or 3D `(x, y, z)` integer texel coordinates from the sequential or NSA MIMG
    /// address operands, supporting both full 32-bit VGPRs and packed 16-bit
    /// (`a16 = true`) coordinates.
    pub(super) fn image_texel_coords(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        addr: &[Operand],
        shape: ImageShape,
        a16: bool,
        offset: usize,
    ) -> Result<Vec<u32>, ShaderError> {
        let components = shape.components();
        let expected_dwords = if a16 {
            components.div_ceil(2)
        } else {
            components
        };
        let regs = flatten_image_addr(addr, expected_dwords, offset)?;
        if !a16 {
            let mut out = Vec::with_capacity(usize::from(components));
            for reg in regs {
                out.push(self.image_coordinate(writer, defined, inst, reg, offset)?);
            }
            return Ok(out);
        }
        let mask = self.constant(Ty::U32, 0xFFFF, offset)?;
        let w0 = self.image_coordinate(writer, defined, inst, regs[0], offset)?;
        let c0 = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, c0, w0, mask]);
        if components == 1 {
            return Ok(vec![c0]);
        }
        let sixteen = self.constant(Ty::U32, 16, offset)?;
        let c1 = writer.id();
        writer.op(OP_SHIFT_RIGHT_LOGICAL, &[self.u32_type, c1, w0, sixteen]);
        if components == 2 {
            return Ok(vec![c0, c1]);
        }
        let w1 = self.image_coordinate(writer, defined, inst, regs[1], offset)?;
        let c2 = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, c2, w1, mask]);
        Ok(vec![c0, c1, c2])
    }

    pub(super) fn construct_coord(&self, writer: &mut Writer, coord_type: u32, comps: &[u32]) -> u32 {
        if comps.len() == 1 {
            comps[0]
        } else {
            let id = writer.id();
            let mut ops = Vec::with_capacity(2 + comps.len());
            ops.extend([coord_type, id]);
            ops.extend_from_slice(comps);
            writer.op(OP_COMPOSITE_CONSTRUCT, &ops);
            id
        }
    }

    pub(super) fn umin_u32(&self, writer: &mut Writer, a: u32, b: u32) -> u32 {
        let id = writer.id();
        writer.op(
            OP_EXT_INST,
            &[self.u32_type, id, self.glsl, GLSL_U_MIN, a, b],
        );
        id
    }

    fn umax_u32(&self, writer: &mut Writer, a: u32, b: u32) -> u32 {
        let id = writer.id();
        writer.op(
            OP_EXT_INST,
            &[self.u32_type, id, self.glsl, GLSL_U_MAX, a, b],
        );
        id
    }

    /// Derives a mip level's spatial extent `max(1, base_dim >> min(mip, 31))`
    /// from a LOD-0 `OpImageQuerySizeLod` result so `OpImageQuerySizeLod` always
    /// executes with uniform LOD `0`.
    pub(super) fn mip_spatial_extent(&self, writer: &mut Writer, base_dim: u32, mip: u32, c31: u32) -> u32 {
        let shift = self.umin_u32(writer, mip, c31);
        let shifted = writer.id();
        writer.op(
            OP_SHIFT_RIGHT_LOGICAL,
            &[self.u32_type, shifted, base_dim, shift],
        );
        self.umax_u32(writer, shifted, self.one)
    }

    pub(super) fn uge_u32(&self, writer: &mut Writer, a: u32, b: u32) -> u32 {
        let id = writer.id();
        writer.op(OP_U_GREATER_THAN_EQUAL, &[self.bool_type, id, a, b]);
        id
    }

    /// One normalized float image coordinate for `image_sample`. The IR's
    /// dwords are untyped, so a value the type table saw as u32 is
    /// reinterpreted rather than converted: a coordinate register is a float
    /// bit pattern the ISA reads as a normalized float.
    pub(super) fn image_float_coordinate(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        reg: u8,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let value = inst.read(Reg::V(reg)).ok_or(ShaderError::Unsupported {
            offset,
            what: "image coordinate",
        })?;
        if !defined.contains(&value) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image coordinate is not defined",
            });
        }
        let id = self.slot(value, offset)?;
        Ok(self.coerce(writer, id, self.ty(value), Ty::F32))
    }

    pub(super) fn decode_rsrc_format(
        &self,
        writer: &mut Writer,
        word1: u32,
        offset: usize,
        need_stencil: bool,
    ) -> Result<RsrcFormatFlags, ShaderError> {
        let shift20 = self.constant(Ty::U32, 20, offset)?;
        let mask9 = self.constant(Ty::U32, 0x1FF, offset)?;
        let fmt_r32ui = self.constant(Ty::U32, FORMAT_R32_UINT, offset)?;
        let fmt_uint_unk = self.constant(Ty::U32, FORMAT_UINT_UNKNOWN, offset)?;
        let fmt_sint = self.constant(Ty::U32, FORMAT_SINT_UNKNOWN, offset)?;

        let shifted = writer.id();
        writer.op(
            OP_SHIFT_RIGHT_LOGICAL,
            &[self.u32_type, shifted, word1, shift20],
        );
        let fmt = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, fmt, shifted, mask9]);

        let is_r32ui = writer.id();
        writer.op(OP_I_EQUAL, &[self.bool_type, is_r32ui, fmt, fmt_r32ui]);
        let is_uint_unknown = writer.id();
        writer.op(
            OP_I_EQUAL,
            &[self.bool_type, is_uint_unknown, fmt, fmt_uint_unk],
        );
        let is_sint = writer.id();
        writer.op(OP_I_EQUAL, &[self.bool_type, is_sint, fmt, fmt_sint]);

        let mut is_any_uint = self.logical_or(writer, is_r32ui, is_uint_unknown);
        let is_stencil = if need_stencil {
            let fmt_stencil = self.constant(Ty::U32, FORMAT_STENCIL_UINT, offset)?;
            let id = writer.id();
            writer.op(OP_I_EQUAL, &[self.bool_type, id, fmt, fmt_stencil]);
            is_any_uint = self.logical_or(writer, is_any_uint, id);
            id
        } else {
            self.false_id
        };

        Ok(RsrcFormatFlags {
            is_r32ui,
            is_uint_unknown,
            is_stencil,
            is_sint,
            is_any_uint,
        })
    }

    pub(super) fn swizzle_stencil_uvec4(&self, writer: &mut Writer, is_stencil: u32, fetched: u32) -> u32 {
        let u4 = self.uvec4_type.expect("uvec4 for stencil swizzle");
        let x = writer.id();
        writer.op(OP_COMPOSITE_EXTRACT, &[self.u32_type, x, fetched, 0]);
        let stencil_vec = self.construct_coord(writer, u4, &[self.zero, x, self.zero, self.one]);
        let res = writer.id();
        writer.op(OP_SELECT, &[u4, res, is_stencil, stencil_vec, fetched]);
        res
    }

    /// Extract the RGBA channels selected by `dmask` (in ascending bit order)
    /// into `inst.writes`.
    pub(super) fn write_image_channels(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        texel: u32,
        dmask: u8,
        offset: usize,
        is_uvec4: bool,
    ) -> Result<(), ShaderError> {
        let channels = (0..4u32).filter(|&ch| (dmask >> ch) & 1 != 0);
        for (channel, &(_, value)) in channels.zip(inst.writes.iter()) {
            // The slot id is the destination unless EXEC masks the
            // write, in which case finish_vector selects into it.
            let dst = self.slot(value, offset)?;
            let target = if self.uses_exec { writer.id() } else { dst };
            if is_uvec4 {
                writer.op(
                    OP_COMPOSITE_EXTRACT,
                    &[self.u32_type, target, texel, channel],
                );
            } else {
                let extracted = writer.id();
                writer.op(
                    OP_COMPOSITE_EXTRACT,
                    &[self.f32_type, extracted, texel, channel],
                );
                writer.op(OP_BITCAST, &[self.u32_type, target, extracted]);
            }
            self.finish_vector_pc_safe(writer, defined, inst, value, target, Ty::U32)?;
        }
        Ok(())
    }

    pub(super) fn pack_d16_writes(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        narrowed: &[u32],
        offset: usize,
    ) -> Result<(), ShaderError> {
        let sixteen = (narrowed.len() > 1)
            .then(|| self.constant(Ty::U32, 16, offset))
            .transpose()?;
        for (pair_idx, &(_, value)) in inst.writes.iter().enumerate() {
            let lo = narrowed[2 * pair_idx];
            let dst = self.slot(value, offset)?;
            let target = if self.uses_exec { writer.id() } else { dst };
            if let Some(&hi) = narrowed.get(2 * pair_idx + 1) {
                let hi_sh = writer.id();
                writer.op(
                    OP_SHIFT_LEFT_LOGICAL,
                    &[self.u32_type, hi_sh, hi, sixteen.expect("shift 16")],
                );
                writer.op(OP_BITWISE_OR, &[self.u32_type, target, lo, hi_sh]);
            } else {
                writer.op(OP_COPY_OBJECT, &[self.u32_type, target, lo]);
            }
            self.finish_vector_pc_safe(writer, defined, inst, value, target, Ty::U32)?;
        }
        Ok(())
    }

    pub(super) fn write_d16_uvec4_channels(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        texel: u32,
        word1: u32,
        dmask: u8,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let flags = self.decode_rsrc_format(writer, word1, offset, true)?;
        let mut narrowed = Vec::with_capacity(dmask.count_ones() as usize);
        for ch in (0..4u32).filter(|&ch| (dmask >> ch) & 1 != 0) {
            let raw_u32 = writer.id();
            writer.op(OP_COMPOSITE_EXTRACT, &[self.u32_type, raw_u32, texel, ch]);
            let raw_f32 = writer.id();
            writer.op(OP_BITCAST, &[self.f32_type, raw_f32, raw_u32]);
            let f16_bits = self.f32_to_f16_bits(writer, raw_f32, false, offset)?;
            let u16_bits = self.saturate16(writer, raw_u32, false, offset)?;
            let s16_bits = self.saturate16(writer, raw_u32, true, offset)?;
            let uint_or_float = writer.id();
            writer.op(
                OP_SELECT,
                &[
                    self.u32_type,
                    uint_or_float,
                    flags.is_any_uint,
                    u16_bits,
                    f16_bits,
                ],
            );
            let selected = writer.id();
            writer.op(
                OP_SELECT,
                &[
                    self.u32_type,
                    selected,
                    flags.is_sint,
                    s16_bits,
                    uint_or_float,
                ],
            );
            narrowed.push(selected);
        }
        self.pack_d16_writes(writer, defined, inst, &narrowed, offset)
    }

    /// Whether an image instruction must be refused because EXEC is narrowed
    /// at it (RFC 0013 section 11.4). With the entry mask it never is. Under a
    /// narrowed one it is accepted only when `allowed` (the form is a load or
    /// an explicit-LOD sample) and every dword of its resource and sampler
    /// operands is wave-uniform, so masked-off lanes read the descriptor the
    /// active lanes read: the value a waterfall loop makes uniform with
    /// `v_readfirstlane_b32` before it loads the descriptor.
    pub(super) fn masked_image_refused(&self, site: (usize, usize), inst: &Inst, allowed: bool) -> bool {
        if !self.uses_exec || !memory_guard_needed(self.program, inst) {
            return false;
        }
        let Fields::Image { rsrc, sampler, .. } = &inst.fields else {
            return true;
        };
        !(allowed
            && self.image_operand_is_uniform(site, inst, rsrc, false)
            && sampler
                .as_ref()
                .is_none_or(|s| self.image_operand_is_uniform(site, inst, s, true)))
    }
}

/// Flatten MIMG address operands (either a single sequential VGPR range or
/// NSA's explicit VGPR list with an optional trailing sequential range) into
/// ordered VGPR indices, verifying exact length `expected_dwords`.
pub(super) fn flatten_image_addr(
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

#[allow(clippy::too_many_arguments)]
pub(super) fn check_image_common_flags(
    dmask: u8,
    allow_partial_dmask: bool,
    r128: bool,
    d16: bool,
    allow_d16: bool,
    tfe: bool,
    lwe: bool,
    slc: bool,
    offset: usize,
) -> Result<(), ShaderError> {
    let valid_dmask = if allow_partial_dmask {
        (1..=0xF).contains(&dmask)
    } else {
        dmask == 0xF
    };
    if !valid_dmask {
        return Err(ShaderError::Unsupported {
            offset,
            what: "image dmask",
        });
    }
    for (flag, what) in [
        (r128, "image r128"),
        (d16 && !allow_d16, "image d16"),
        (tfe, "image tfe"),
        (lwe, "image lwe"),
        (slc, "image slc"),
    ] {
        if flag {
            return Err(ShaderError::Unsupported { offset, what });
        }
    }
    Ok(())
}

/// Why an MIMG `dim` is outside the supported image shapes, named by the shape
/// it asks for.
///
/// `dim` is the instruction's address dimensionality: 0 (1D), 1 (2D), 2 (3D),
/// 4 (1D array), and 5 (2D array) are supported; 3 (cube) and 6/7 (MSAA) are
/// refused.
pub(super) fn image_dim_refusal(dim: u8) -> &'static str {
    match dim {
        3 => "cube image",
        6 => "2D MSAA image",
        _ => "2D MSAA array image",
    }
}
