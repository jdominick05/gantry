//! `image_store*` and `image_atomic_*` dispatch and coordinate store lowering.
use super::*;

impl StageEmit<'_> {
    pub(super) fn image_store_dispatch(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        mip: bool,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let Fields::Image {
            data,
            addr,
            rsrc,
            dmask,
            dim,
            r128,
            a16,
            d16,
            tfe,
            lwe,
            cache,
            ..
        } = &inst.fields
        else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let Some(shape) = ImageShape::from_mimg_dim(*dim) else {
            return Err(ShaderError::Unsupported {
                offset,
                what: image_dim_refusal(*dim),
            });
        };
        check_image_common_flags(
            *dmask, true, *r128, *d16, true, *tfe, *lwe, cache.slc, offset,
        )?;
        let components = shape.components();
        let total = components + u8::from(mip);
        let expected_dwords = if *a16 { total.div_ceil(2) } else { total };
        let regs = flatten_image_addr(addr, expected_dwords, offset)?;
        if mip {
            let mip_reg = regs[usize::from(expected_dwords - 1)];
            let mip_val = inst.read(Reg::V(mip_reg));
            let known_zero = mip_val
                .and_then(|v| self.const_u32.get(&v).copied())
                .is_some_and(|bits| {
                    if !*a16 {
                        bits == 0
                    } else if total % 2 == 1 {
                        (bits & 0xFFFF) == 0
                    } else {
                        (bits >> 16) == 0
                    }
                });
            if !known_zero {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "non-zero mip image store",
                });
            }
        }
        let coord_components =
            self.unpack_u32_list(writer, defined, inst, &regs, components, *a16, offset)?;
        self.emit_image_store_with_coords(
            writer,
            defined,
            inst,
            shape,
            rsrc,
            data,
            &coord_components,
            *dmask,
            *d16,
            offset,
        )
    }

    pub(super) fn image_atomic(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        spec: ImageAtomicSpec,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let Fields::Image {
            data,
            addr,
            rsrc,
            dmask,
            dim,
            r128,
            a16,
            d16,
            tfe,
            lwe,
            cache,
            ..
        } = &inst.fields
        else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let Some(shape) = ImageShape::from_mimg_dim(*dim) else {
            return Err(ShaderError::Unsupported {
                offset,
                what: image_dim_refusal(*dim),
            });
        };
        if !shape.is_storage_supported() {
            return Err(ShaderError::Unsupported {
                offset,
                what: "cube image",
            });
        }
        let wide = match (spec.compare_exchange, *dmask) {
            (false, 0x1) | (true, 0x3) => false,
            (false, 0x3) | (true, 0xF) => true,
            _ => {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "image dmask",
                });
            }
        };
        check_image_common_flags(
            0xF, false, *r128, *d16, false, *tfe, *lwe, cache.slc, offset,
        )?;
        let Operand::Scalar {
            code: rsrc,
            dwords: 8,
        } = rsrc
        else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image descriptor",
            });
        };
        let unit_dwords = if wide { 2 } else { 1 };
        let want_data_dwords = if spec.compare_exchange {
            2 * unit_dwords
        } else {
            unit_dwords
        };
        let Operand::Vector { reg: vdata, dwords } = *data else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image data",
            });
        };
        if dwords != want_data_dwords {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image data",
            });
        }
        let want_writes = if cache.glc { unit_dwords as usize } else { 0 };
        if inst.writes.len() != want_writes {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image write count",
            });
        }

        let func_map = if wide {
            self.atomic64_fns
        } else {
            self.atomic_fns
        };
        let Some(&func) = func_map.get(&(shape.index(), spec.op)) else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image set",
            });
        };
        let components = shape.components();
        let coord_type = match components {
            1 => self.u32_type,
            2 => self.uvec2_type.expect("uvec2 for storage atomic"),
            _ => self.vec3_type,
        };
        let expected_dwords = if *a16 {
            components.div_ceil(2)
        } else {
            components
        };
        let regs = flatten_image_addr(addr, expected_dwords, offset)?;
        let coord_comps =
            self.unpack_u32_list(writer, defined, inst, &regs, components, *a16, offset)?;
        let coord = self.construct_coord(writer, coord_type, &coord_comps);
        let slot = self.read_sgpr_u32(
            defined,
            inst,
            *rsrc,
            "texture descriptor",
            "texture descriptor is not defined",
            offset,
        )?;
        let code3 = rsrc.checked_add(3).ok_or(ShaderError::Unsupported {
            offset,
            what: "texture descriptor",
        })?;
        let word3 = self.read_sgpr_u32(
            defined,
            inst,
            code3,
            "texture descriptor",
            "texture descriptor is not defined",
            offset,
        )?;
        let slot_in_range = self.slot_in_nonzero_range(
            writer,
            slot,
            TextureReflection::STORAGE_IMAGE_SLOTS - 1,
            offset,
        )?;
        let tsharp_ok = self.is_tsharp_word3(writer, word3, offset)?;
        let slot_valid = self.logical_and(writer, slot_in_range, tsharp_ok);
        let (call_slot, slot_allowed) = if wide {
            let rsrc7 = rsrc.checked_add(7).ok_or(ShaderError::Unsupported {
                offset,
                what: "image descriptor",
            })?;
            let slot64 = self.read_sgpr_u32(
                defined,
                inst,
                rsrc7,
                "texture descriptor",
                "texture descriptor is not defined",
                offset,
            )?;
            let slot64_in_range = self.slot_in_nonzero_range(
                writer,
                slot64,
                TextureReflection::STORAGE_IMAGE_SLOTS - 1,
                offset,
            )?;
            (slot64, self.logical_and(writer, slot_valid, slot64_in_range))
        } else {
            (slot, slot_valid)
        };

        let read_v = |idx: u8, writer: &mut Writer| -> Result<u32, ShaderError> {
            let reg = vdata.checked_add(idx).ok_or(ShaderError::Unsupported {
                offset,
                what: "image data",
            })?;
            self.read_vgpr(
                writer,
                defined,
                inst,
                reg,
                Ty::U32,
                "image data",
                "image data is not defined",
                offset,
            )
        };
        let (val_arg, cmp_arg) = if wide {
            let lo = read_v(0, writer)?;
            let hi = read_v(1, writer)?;
            let v64 = self.pack_u64(writer, lo, hi);
            let cmp64 = if spec.compare_exchange {
                let clo = read_v(2, writer)?;
                let chi = read_v(3, writer)?;
                Some(self.pack_u64(writer, clo, chi))
            } else {
                None
            };
            (v64, cmp64)
        } else {
            let v32 = read_v(0, writer)?;
            let cmp32 = if spec.compare_exchange {
                Some(read_v(1, writer)?)
            } else {
                None
            };
            (v32, cmp32)
        };

        let exec_guard = self.side_effect_guard(writer, defined, inst)?;
        // Keep `call_slot` wave-uniform rather than wrapping it in a per-lane
        // `OpSelect(exec, call_slot, 0)`: `allowed` already branches before
        // `OpCopyObject`, `OpAccessChain`, and the atomic op, whereas a
        // lane-divergent slot forces `NonUniform` waterfall loops (which on
        // RDNA3/gfx1100 trigger an AMDGPU `SIWholeQuadMode` infinite-loop
        // miscompile in WQM fragment shaders).
        let allowed = match exec_guard {
            Some(exec) => self.logical_and(writer, exec, slot_allowed),
            None => slot_allowed,
        };
        let ret_type = if wide { self.u64_type } else { self.u32_type };
        let target = if !wide && cache.glc {
            let dst = self.slot(inst.writes[0].1, offset)?;
            if self.uses_exec { writer.id() } else { dst }
        } else {
            writer.id()
        };
        if let Some(cmp_val) = cmp_arg {
            writer.op(
                OP_FUNCTION_CALL,
                &[
                    ret_type,
                    target,
                    func.function,
                    call_slot,
                    coord,
                    val_arg,
                    cmp_val,
                    allowed,
                ],
            );
        } else {
            writer.op(
                OP_FUNCTION_CALL,
                &[
                    ret_type,
                    target,
                    func.function,
                    call_slot,
                    coord,
                    val_arg,
                    allowed,
                ],
            );
        }
        if cache.glc {
            if wide {
                const OP_U_CONVERT: u32 = 113;
                const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
                let lo_val = inst.writes[0].1;
                let hi_val = inst.writes[1].1;
                let lo_id = if self.uses_exec {
                    writer.id()
                } else {
                    self.slot(lo_val, offset)?
                };
                writer.op(OP_U_CONVERT, &[self.u32_type, lo_id, target]);
                let hi64 = writer.id();
                writer.op(
                    OP_SHIFT_RIGHT_LOGICAL,
                    &[self.u64_type, hi64, target, self.shift32],
                );
                let hi_id = if self.uses_exec {
                    writer.id()
                } else {
                    self.slot(hi_val, offset)?
                };
                writer.op(OP_U_CONVERT, &[self.u32_type, hi_id, hi64]);
                self.finish_vector_masked(writer, defined, inst, lo_val, lo_id, Ty::U32, exec_guard)?;
                self.finish_vector_masked(writer, defined, inst, hi_val, hi_id, Ty::U32, exec_guard)?;
            } else {
                let value = inst.writes[0].1;
                self.finish_vector_masked(writer, defined, inst, value, target, Ty::U32, exec_guard)?;
            }
        }
        Ok(())
    }

    pub(in crate::spirv::emit_stage) fn image_store(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), ShaderError> {
        self.image_store_dispatch(writer, defined, inst, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_image_store_with_coords(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        shape: ImageShape,
        rsrc: &Operand,
        data: &Operand,
        coord_components: &[u32],
        dmask: u8,
        d16: bool,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let Operand::Scalar {
            code: rsrc,
            dwords: 8,
        } = rsrc
        else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image descriptor",
            });
        };
        let count = dmask.count_ones() as u8;
        let want_data_dwords = if d16 { count.div_ceil(2) } else { count };
        let Operand::Vector { reg: vdata, dwords } = *data else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image data",
            });
        };
        if dwords != want_data_dwords {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image data",
            });
        }
        let coord_type = match shape.components() {
            1 => Some(self.u32_type),
            2 => self.uvec2_type,
            _ => Some(self.vec3_type),
        };
        let (
            Some(storage),
            Some(uint_storage),
            Some(uint_unknown_storage),
            Some(sint_storage),
            Some(coord_type),
            Some(texel_type),
            Some(u4),
            Some(i4),
        ) = (
            self.storage[shape.index()],
            self.uint_storage[shape.index()],
            self.uint_unknown_storage[shape.index()],
            self.sint_storage[shape.index()],
            coord_type,
            self.texel_type,
            self.uvec4_type,
            self.ivec4_type,
        )
        else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image set",
            });
        };

        let slot = self.read_sgpr_u32(
            defined,
            inst,
            *rsrc,
            "texture descriptor",
            "texture descriptor is not defined",
            offset,
        )?;
        let code1 = rsrc.checked_add(1).ok_or(ShaderError::Unsupported {
            offset,
            what: "texture descriptor",
        })?;
        let word1 = self.read_sgpr_u32(
            defined,
            inst,
            code1,
            "texture descriptor",
            "texture descriptor is not defined",
            offset,
        )?;
        let code3 = rsrc.checked_add(3).ok_or(ShaderError::Unsupported {
            offset,
            what: "texture descriptor",
        })?;
        let word3 = self.read_sgpr_u32(
            defined,
            inst,
            code3,
            "texture descriptor",
            "texture descriptor is not defined",
            offset,
        )?;
        let flags = self.decode_rsrc_format(writer, word1, offset, false)?;
        let unk_or_sint = self.logical_or(writer, flags.is_uint_unknown, flags.is_sint);
        let any_int = self.logical_or(writer, flags.is_r32ui, unk_or_sint);
        let is_float = writer.id();
        writer.op(OP_LOGICAL_NOT, &[self.bool_type, is_float, any_int]);

        let coord = self.construct_coord(writer, coord_type, coord_components);

        let (texel_f32, texel_u32, texel_i32) = if dmask != 0xF {
            let f32_zero = self.constant(Ty::F32, 0, offset)?;
            if d16 {
                let mut raw = Vec::with_capacity(usize::from(want_data_dwords));
                for i in 0..want_data_dwords {
                    let reg = vdata.checked_add(i).ok_or(ShaderError::Unsupported {
                        offset,
                        what: "image data",
                    })?;
                    raw.push(self.read_vgpr(
                        writer,
                        defined,
                        inst,
                        reg,
                        Ty::U32,
                        "image data",
                        "image data is not defined",
                        offset,
                    )?);
                }
                let mask = self.constant(Ty::U32, 0xFFFF, offset)?;
                let sixteen = self.constant(Ty::U32, 16, offset)?;
                let mut f_channels = [f32_zero; 4];
                let mut u_channels = [self.zero; 4];
                let mut s_channels = [self.zero; 4];
                let mut k = 0usize;
                for ch in 0..4usize {
                    if (dmask >> ch) & 1 == 0 {
                        continue;
                    }
                    let word = raw[k / 2];
                    let high = k % 2 == 1;
                    f_channels[ch] = self.half_to_f32(writer, word, high, offset)?;
                    let shifted = if high {
                        let s = writer.id();
                        writer.op(OP_SHIFT_RIGHT_LOGICAL, &[self.u32_type, s, word, sixteen]);
                        s
                    } else {
                        word
                    };
                    let u_val = writer.id();
                    writer.op(OP_BITWISE_AND, &[self.u32_type, u_val, shifted, mask]);
                    u_channels[ch] = u_val;
                    s_channels[ch] = self.extend16(writer, u_val, true, offset)?;
                    k += 1;
                }
                let texel_f32 = writer.id();
                writer.op(
                    OP_COMPOSITE_CONSTRUCT,
                    &[
                        texel_type,
                        texel_f32,
                        f_channels[0],
                        f_channels[1],
                        f_channels[2],
                        f_channels[3],
                    ],
                );
                let texel_u32 = writer.id();
                writer.op(
                    OP_COMPOSITE_CONSTRUCT,
                    &[
                        u4,
                        texel_u32,
                        u_channels[0],
                        u_channels[1],
                        u_channels[2],
                        u_channels[3],
                    ],
                );
                let s_u32 = writer.id();
                writer.op(
                    OP_COMPOSITE_CONSTRUCT,
                    &[
                        u4,
                        s_u32,
                        s_channels[0],
                        s_channels[1],
                        s_channels[2],
                        s_channels[3],
                    ],
                );
                let texel_i32 = writer.id();
                writer.op(OP_BITCAST, &[i4, texel_i32, s_u32]);
                (texel_f32, texel_u32, texel_i32)
            } else {
                let read_channels = |writer: &mut Writer,
                                     ty: Ty,
                                     vec_ty: u32,
                                     zero_id: u32|
                 -> Result<u32, ShaderError> {
                    let mut channels = [zero_id; 4];
                    let mut k = 0u8;
                    for (ch, channel) in channels.iter_mut().enumerate() {
                        if (dmask >> ch) & 1 == 0 {
                            continue;
                        }
                        let reg = vdata.checked_add(k).ok_or(ShaderError::Unsupported {
                            offset,
                            what: "image data",
                        })?;
                        *channel = self.read_vgpr(
                            writer,
                            defined,
                            inst,
                            reg,
                            ty,
                            "image data",
                            "image data is not defined",
                            offset,
                        )?;
                        k += 1;
                    }
                    let texel = writer.id();
                    writer.op(
                        OP_COMPOSITE_CONSTRUCT,
                        &[
                            vec_ty,
                            texel,
                            channels[0],
                            channels[1],
                            channels[2],
                            channels[3],
                        ],
                    );
                    Ok(texel)
                };
                let texel_f32 = read_channels(writer, Ty::F32, texel_type, f32_zero)?;
                let texel_u32 = read_channels(writer, Ty::U32, u4, self.zero)?;
                let texel_i32 = writer.id();
                writer.op(OP_BITCAST, &[i4, texel_i32, texel_u32]);
                (texel_f32, texel_u32, texel_i32)
            }
        } else if d16 {
            let d0 = self.read_vgpr(
                writer,
                defined,
                inst,
                vdata,
                Ty::U32,
                "image data",
                "image data is not defined",
                offset,
            )?;
            let reg1 = vdata.checked_add(1).ok_or(ShaderError::Unsupported {
                offset,
                what: "image data",
            })?;
            let d1 = self.read_vgpr(
                writer,
                defined,
                inst,
                reg1,
                Ty::U32,
                "image data",
                "image data is not defined",
                offset,
            )?;
            let f_channels = [
                self.half_to_f32(writer, d0, false, offset)?,
                self.half_to_f32(writer, d0, true, offset)?,
                self.half_to_f32(writer, d1, false, offset)?,
                self.half_to_f32(writer, d1, true, offset)?,
            ];
            let texel_f32 = writer.id();
            writer.op(
                OP_COMPOSITE_CONSTRUCT,
                &[
                    texel_type,
                    texel_f32,
                    f_channels[0],
                    f_channels[1],
                    f_channels[2],
                    f_channels[3],
                ],
            );

            let mask = self.constant(Ty::U32, 0xFFFF, offset)?;
            let sixteen = self.constant(Ty::U32, 16, offset)?;
            let unpack_u16 = |writer: &mut Writer, word: u32, high: bool| {
                let shifted = if high {
                    let s = writer.id();
                    writer.op(OP_SHIFT_RIGHT_LOGICAL, &[self.u32_type, s, word, sixteen]);
                    s
                } else {
                    word
                };
                let masked = writer.id();
                writer.op(OP_BITWISE_AND, &[self.u32_type, masked, shifted, mask]);
                masked
            };
            let u_channels = [
                unpack_u16(writer, d0, false),
                unpack_u16(writer, d0, true),
                unpack_u16(writer, d1, false),
                unpack_u16(writer, d1, true),
            ];
            let texel_u32 = writer.id();
            writer.op(
                OP_COMPOSITE_CONSTRUCT,
                &[
                    u4,
                    texel_u32,
                    u_channels[0],
                    u_channels[1],
                    u_channels[2],
                    u_channels[3],
                ],
            );
            let s_channels = [
                self.extend16(writer, u_channels[0], true, offset)?,
                self.extend16(writer, u_channels[1], true, offset)?,
                self.extend16(writer, u_channels[2], true, offset)?,
                self.extend16(writer, u_channels[3], true, offset)?,
            ];
            let s_u32 = writer.id();
            writer.op(
                OP_COMPOSITE_CONSTRUCT,
                &[
                    u4,
                    s_u32,
                    s_channels[0],
                    s_channels[1],
                    s_channels[2],
                    s_channels[3],
                ],
            );
            let texel_i32 = writer.id();
            writer.op(OP_BITCAST, &[i4, texel_i32, s_u32]);
            (texel_f32, texel_u32, texel_i32)
        } else {
            let read_channels =
                |writer: &mut Writer, ty: Ty, vec_ty: u32| -> Result<u32, ShaderError> {
                    let mut channels = [0u32; 4];
                    for (i, channel) in channels.iter_mut().enumerate() {
                        let reg = vdata.checked_add(i as u8).ok_or(ShaderError::Unsupported {
                            offset,
                            what: "image data",
                        })?;
                        *channel = self.read_vgpr(
                            writer,
                            defined,
                            inst,
                            reg,
                            ty,
                            "image data",
                            "image data is not defined",
                            offset,
                        )?;
                    }
                    let texel = writer.id();
                    writer.op(
                        OP_COMPOSITE_CONSTRUCT,
                        &[
                            vec_ty,
                            texel,
                            channels[0],
                            channels[1],
                            channels[2],
                            channels[3],
                        ],
                    );
                    Ok(texel)
                };
            let texel_f32 = read_channels(writer, Ty::F32, texel_type)?;
            let texel_u32 = read_channels(writer, Ty::U32, u4)?;
            let texel_i32 = writer.id();
            writer.op(OP_BITCAST, &[i4, texel_i32, texel_u32]);
            (texel_f32, texel_u32, texel_i32)
        };

        let slot_in_range = self.slot_in_nonzero_range(
            writer,
            slot,
            TextureReflection::STORAGE_IMAGE_SLOTS - 1,
            offset,
        )?;
        let tsharp_ok = self.is_tsharp_word3(writer, word3, offset)?;
        let slot_valid = self.logical_and(writer, slot_in_range, tsharp_ok);
        let exec_guard = self.side_effect_guard(writer, defined, inst)?;
        // Keep `slot` wave-uniform rather than wrapping it in a per-lane
        // `OpSelect(exec, slot, 0)`: `allowed` already branches before
        // `OpCopyObject`, `OpAccessChain`, `OpLoad`, and `OpImageWrite`,
        // whereas a lane-divergent slot forces `NonUniform` waterfall loops
        // (which on RDNA3/gfx1100 trigger an AMDGPU `SIWholeQuadMode`
        // infinite-loop miscompile in WQM fragment shaders).
        let call_slot = slot;
        let allowed = match exec_guard {
            Some(exec) => self.logical_and(writer, exec, slot_valid),
            None => slot_valid,
        };
        let allowed_float = self.logical_and(writer, allowed, is_float);
        let allowed_r32ui = self.logical_and(writer, allowed, flags.is_r32ui);
        let allowed_uint_unknown = self.logical_and(writer, allowed, flags.is_uint_unknown);
        let allowed_sint = self.logical_and(writer, allowed, flags.is_sint);

        for (helper_fn, texel, guard) in [
            (
                storage.store.expect("float store helper").function,
                texel_f32,
                allowed_float,
            ),
            (
                uint_storage.store.expect("r32ui store helper").function,
                texel_u32,
                allowed_r32ui,
            ),
            (
                uint_unknown_storage
                    .store
                    .expect("uint unknown store helper")
                    .function,
                texel_u32,
                allowed_uint_unknown,
            ),
            (
                sint_storage.store.expect("sint store helper").function,
                texel_i32,
                allowed_sint,
            ),
        ] {
            let call_id = writer.id();
            writer.op(
                OP_FUNCTION_CALL,
                &[
                    self.void_type,
                    call_id,
                    helper_fn,
                    call_slot,
                    coord,
                    texel,
                    guard,
                ],
            );
        }
        Ok(())
    }
}
