//! MIMG instruction dispatch, `image_load*`, and load/load-mip helper emission.
use super::*;

impl StageEmit<'_> {
    pub(in crate::spirv::emit_stage) fn mimg_inst(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        site: (usize, usize),
    ) -> Result<(), ShaderError> {
        match parse_mimg(inst.name()) {
            Some(MimgOp::Load { mip: false }) => self.image_load(writer, defined, inst, site),
            Some(MimgOp::Load { mip: true }) => self.image_load_mip(writer, defined, inst, site),
            Some(MimgOp::Store { mip }) => self.image_store_dispatch(writer, defined, inst, mip),
            Some(MimgOp::GetResinfo) => self.image_get_resinfo(writer, defined, inst, site),
            Some(op @ (MimgOp::GetLod | MimgOp::Sample(_) | MimgOp::Gather4(_))) => {
                self.image_sample_family(writer, defined, inst, site, op)
            }
            Some(MimgOp::Atomic(spec)) => self.image_atomic(writer, defined, inst, spec),
            None => Err(ShaderError::Unsupported {
                offset: inst.machine.offset,
                what: inst.name(),
            }),
        }
    }

    pub(in crate::spirv::emit_stage) fn image_load(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        site: (usize, usize),
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let Fields::Image {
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
        // The descriptor load and the fetch run for the whole wave, so a
        // narrowed EXEC would let masked-off lanes touch a descriptor they did
        // not select. It is accepted only when every descriptor word is
        // wave-uniform (RFC 0013 section 11.4): the clamp and extent select
        // below make the coordinates safe and the destination write is
        // EXEC-selected.
        if self.masked_image_refused(site, inst, true) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "masked image load",
            });
        }
        let coords = self.image_texel_coords(writer, defined, inst, addr, shape, *a16, offset)?;
        let Operand::Scalar {
            code: rsrc_code,
            dwords: 8,
        } = rsrc
        else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image descriptor",
            });
        };
        let coord_type = match shape.components() {
            1 => Some(self.u32_type),
            2 => self.uvec2_type,
            _ => Some(self.vec3_type),
        };
        let (Some(helper), Some(coord_type), Some(u4), Some(u4_zero)) = (
            self.load_helpers[shape.index()],
            coord_type,
            self.uvec4_type,
            self.uvec4_zero,
        ) else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image set",
            });
        };
        let want_writes = if *d16 {
            (dmask.count_ones() as usize).div_ceil(2)
        } else {
            dmask.count_ones() as usize
        };
        if inst.writes.len() != want_writes {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image write count",
            });
        }

        // T# words 0-3 (and 4 for 3D / arrays): the slot, format/extent fields,
        // and word 3's TYPE field (bits 31:28 >= 8).
        let word = |index: u8| -> Result<u32, ShaderError> {
            let code = rsrc_code.checked_add(index).ok_or(ShaderError::Unsupported {
                offset,
                what: "texture descriptor",
            })?;
            let value = inst.read(Reg::S(code)).ok_or(ShaderError::Unsupported {
                offset,
                what: "texture descriptor",
            })?;
            if !defined.contains(&value) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "texture descriptor is not defined",
                });
            }
            if self.ty(value) == Ty::Bool {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "raw mask read",
                });
            }
            self.slot(value, offset)
        };
        let slot = word(0)?;
        let word1 = word(1)?;
        let word2 = word(2)?;
        let word3 = word(3)?;

        // RFC 0005 section 4.4: width - 1 is word 1 [31:30] plus word 2 [13:0].
        let thirty = self.constant(Ty::U32, 30, offset)?;
        let three = self.constant(Ty::U32, 3, offset)?;
        let two = self.constant(Ty::U32, 2, offset)?;
        let width_low_mask = self.constant(Ty::U32, 0x3FFF, offset)?;
        let high = writer.id();
        writer.op(
            OP_SHIFT_RIGHT_LOGICAL,
            &[self.u32_type, high, word1, thirty],
        );
        let high_bits = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, high_bits, high, three]);
        let low = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, low, word2, width_low_mask]);
        let low_bits = writer.id();
        writer.op(OP_SHIFT_LEFT_LOGICAL, &[self.u32_type, low_bits, low, two]);
        let width_minus_one = writer.id();
        writer.op(
            OP_BITWISE_OR,
            &[self.u32_type, width_minus_one, high_bits, low_bits],
        );

        let mut clamped_coords = Vec::with_capacity(coords.len());
        let x = coords[0];
        clamped_coords.push(self.umin_u32(writer, x, width_minus_one));
        let mut inside = self.uge_u32(writer, width_minus_one, x);

        if matches!(shape, ImageShape::D2 | ImageShape::D2Array | ImageShape::D3) {
            let fourteen = self.constant(Ty::U32, 14, offset)?;
            let height_mask = self.constant(Ty::U32, 0xFFFF, offset)?;
            let height = writer.id();
            writer.op(
                OP_SHIFT_RIGHT_LOGICAL,
                &[self.u32_type, height, word2, fourteen],
            );
            let height_minus_one = writer.id();
            writer.op(
                OP_BITWISE_AND,
                &[self.u32_type, height_minus_one, height, height_mask],
            );
            let y = coords[1];
            clamped_coords.push(self.umin_u32(writer, y, height_minus_one));
            let inside_y = self.uge_u32(writer, height_minus_one, y);
            inside = self.logical_and(writer, inside, inside_y);
        }

        if matches!(
            shape,
            ImageShape::D1Array | ImageShape::D2Array | ImageShape::D3
        ) {
            // SQ_IMG_RSRC_WORD4: [12:0] DEPTH (depth - 1 for 3D, last_array for
            // arrays); [28:16] BASE_ARRAY for arrays.
            let word4 = word(4)?;
            let depth_mask = self.constant(Ty::U32, 0x1FFF, offset)?;
            let depth_or_last = writer.id();
            writer.op(
                OP_BITWISE_AND,
                &[self.u32_type, depth_or_last, word4, depth_mask],
            );
            let third = *coords.last().expect("third or slice coordinate");
            if shape == ImageShape::D3 {
                clamped_coords.push(self.umin_u32(writer, third, depth_or_last));
                let inside_z = self.uge_u32(writer, depth_or_last, third);
                inside = self.logical_and(writer, inside, inside_z);
            } else {
                let sixteen = self.constant(Ty::U32, 16, offset)?;
                let shifted_base = writer.id();
                writer.op(
                    OP_SHIFT_RIGHT_LOGICAL,
                    &[self.u32_type, shifted_base, word4, sixteen],
                );
                let base_array = writer.id();
                writer.op(
                    OP_BITWISE_AND,
                    &[self.u32_type, base_array, shifted_base, depth_mask],
                );
                let last_ge_base = self.uge_u32(writer, depth_or_last, base_array);
                let diff = writer.id();
                writer.op(OP_I_SUB, &[self.u32_type, diff, depth_or_last, base_array]);
                let max_slice = writer.id();
                writer.op(
                    OP_SELECT,
                    &[self.u32_type, max_slice, last_ge_base, diff, self.zero],
                );
                clamped_coords.push(self.umin_u32(writer, third, max_slice));
                let slice_in_range = self.uge_u32(writer, max_slice, third);
                let inside_slice = self.logical_and(writer, last_ge_base, slice_in_range);
                inside = self.logical_and(writer, inside, inside_slice);
            }
        }

        let (gated_slot, _) = self.gate_image_slots(
            writer, defined, inst, site, rsrc, None, slot, None, false,
        )?;
        let coordinates = self.construct_coord(writer, coord_type, &clamped_coords);
        let texel = writer.id();
        writer.op(
            OP_FUNCTION_CALL,
            &[u4, texel, helper.function, gated_slot, word1, word3, coordinates],
        );
        let result = writer.id();
        writer.op(OP_SELECT, &[u4, result, inside, texel, u4_zero]);
        if *d16 {
            self.write_d16_uvec4_channels(writer, defined, inst, result, word1, *dmask, offset)
        } else {
            self.write_image_channels(writer, defined, inst, result, *dmask, offset, true)
        }
    }

    fn image_load_mip(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        site: (usize, usize),
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let Fields::Image {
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
        // RFC 0013 section 11.4: `image_load_mip` clamps coordinates and mip
        // level in `load_mip_helpers` and writes EXEC-selected destination
        // channels, so it is accepted under a narrowed EXEC when its resource
        // descriptor is wave-uniform, matching `image_load`.
        if self.masked_image_refused(site, inst, true) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "masked image load",
            });
        }
        let components = shape.components();
        let total = components + 1;
        let expected_dwords = if *a16 { total.div_ceil(2) } else { total };
        let regs = flatten_image_addr(addr, expected_dwords, offset)?;
        let vals = self.unpack_u32_list(writer, defined, inst, &regs, total, *a16, offset)?;
        let (coords, mip) = (
            &vals[..usize::from(components)],
            vals[usize::from(components)],
        );

        let Operand::Scalar {
            code: rsrc_code,
            dwords: 8,
        } = rsrc
        else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image descriptor",
            });
        };
        let coord_type = match components {
            1 => Some(self.u32_type),
            2 => self.uvec2_type,
            _ => Some(self.vec3_type),
        };
        let (Some(helper), Some(coord_type), Some(u4)) = (
            self.load_mip_helpers[shape.index()],
            coord_type,
            self.uvec4_type,
        ) else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image set",
            });
        };
        let want_writes = if *d16 {
            (dmask.count_ones() as usize).div_ceil(2)
        } else {
            dmask.count_ones() as usize
        };
        if inst.writes.len() != want_writes {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image write count",
            });
        }
        let slot = self.read_sgpr_u32(
            defined,
            inst,
            *rsrc_code,
            "texture descriptor",
            "texture descriptor is not defined",
            offset,
        )?;
        let code1 = rsrc_code.checked_add(1).ok_or(ShaderError::Unsupported {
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
        let code3 = rsrc_code.checked_add(3).ok_or(ShaderError::Unsupported {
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
        let (gated_slot, _) = self.gate_image_slots(
            writer, defined, inst, site, rsrc, None, slot, None, false,
        )?;
        let raw_coord = self.construct_coord(writer, coord_type, coords);
        let result = writer.id();
        writer.op(
            OP_FUNCTION_CALL,
            &[u4, result, helper.function, gated_slot, word1, word3, raw_coord, mip],
        );
        if *d16 {
            self.write_d16_uvec4_channels(writer, defined, inst, result, word1, *dmask, offset)
        } else {
            self.write_image_channels(writer, defined, inst, result, *dmask, offset, true)
        }
    }

    pub(in crate::spirv::emit_stage) fn emit_load_helper(
        &self,
        writer: &mut Writer,
        shape: ImageShape,
        helper: LoadHelperIds,
    ) -> Result<(), ShaderError> {
        let u4 = self.uvec4_type.expect("uvec4 for image_load");
        let i4 = self.ivec4_type.expect("ivec4 for image_load");
        let v4 = self.texel_type.expect("v4float for image_load");
        let u4_zero = self.uvec4_zero.expect("uvec4_zero for image_load");
        let f_images = self.images[shape.index()].expect("load float image");
        let u_images = self.uint_images[shape.index()].expect("load uint image");
        let s_images = self.sint_images[shape.index()].expect("load sint image");
        let coord_ty = match shape.components() {
            1 => self.u32_type,
            2 => self.uvec2_type.expect("uvec2 for image_load"),
            _ => self.vec3_type,
        };

        writer.op(
            OP_FUNCTION,
            &[
                u4,
                helper.function,
                self.helper_fn_control(HelperClass::Heavy),
                helper.function_type,
            ],
        );
        let raw_slot = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, raw_slot]);
        let word1 = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, word1]);
        let word3 = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, word3]);
        let clamped_coord = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[coord_ty, clamped_coord]);

        self.emit_null_guard_fn(
            writer,
            u4,
            raw_slot,
            word3,
            helper.storage.map(|_| word1),
            None,
            |_, _| Ok(u4_zero),
            |s, w, _valid_bb, is_storage| {
                w.op(OP_COPY_OBJECT, &[s.u32_type, helper.slot_param, raw_slot]);
                let flags = s.decode_rsrc_format(w, word1, 0, true)?;

                let emit_sampled = |w: &mut Writer| -> (u32, u32) {
                    let uint_bb = w.id();
                    let non_uint_bb = w.id();
                    let outer_merge = w.id();
                    w.op(OP_SELECTION_MERGE, &[outer_merge, 0]);
                    w.op(
                        OP_BRANCH_CONDITIONAL,
                        &[flags.is_any_uint, uint_bb, non_uint_bb],
                    );

                    w.op(OP_LABEL, &[uint_bb]);
                    let u_el = w.id();
                    w.op(
                        OP_ACCESS_CHAIN,
                        &[u_images.element, u_el, u_images.variable, helper.slot_param],
                    );
                    w.op(OP_LOAD, &[u_images.image, helper.uint_image, u_el]);
                    let u_fetched = w.id();
                    w.op(
                        OP_IMAGE_FETCH,
                        &[
                            u4,
                            u_fetched,
                            helper.uint_image,
                            clamped_coord,
                            IMAGE_OPERAND_LOD,
                            s.zero,
                        ],
                    );
                    let uint_res = s.swizzle_stencil_uvec4(w, flags.is_stencil, u_fetched);
                    w.op(OP_BRANCH, &[outer_merge]);

                    w.op(OP_LABEL, &[non_uint_bb]);
                    let sint_bb = w.id();
                    let float_bb = w.id();
                    let inner_merge = w.id();
                    w.op(OP_SELECTION_MERGE, &[inner_merge, 0]);
                    w.op(OP_BRANCH_CONDITIONAL, &[flags.is_sint, sint_bb, float_bb]);

                    w.op(OP_LABEL, &[sint_bb]);
                    let s_el = w.id();
                    w.op(
                        OP_ACCESS_CHAIN,
                        &[s_images.element, s_el, s_images.variable, helper.slot_param],
                    );
                    w.op(OP_LOAD, &[s_images.image, helper.sint_image, s_el]);
                    let s_fetched = w.id();
                    w.op(
                        OP_IMAGE_FETCH,
                        &[
                            i4,
                            s_fetched,
                            helper.sint_image,
                            clamped_coord,
                            IMAGE_OPERAND_LOD,
                            s.zero,
                        ],
                    );
                    let sint_res = w.id();
                    w.op(OP_BITCAST, &[u4, sint_res, s_fetched]);
                    w.op(OP_BRANCH, &[inner_merge]);

                    w.op(OP_LABEL, &[float_bb]);
                    let f_el = w.id();
                    w.op(
                        OP_ACCESS_CHAIN,
                        &[f_images.element, f_el, f_images.variable, helper.slot_param],
                    );
                    w.op(OP_LOAD, &[f_images.image, helper.float_image, f_el]);
                    let f_fetched = w.id();
                    w.op(
                        OP_IMAGE_FETCH,
                        &[
                            v4,
                            f_fetched,
                            helper.float_image,
                            clamped_coord,
                            IMAGE_OPERAND_LOD,
                            s.zero,
                        ],
                    );
                    let float_res = w.id();
                    w.op(OP_BITCAST, &[u4, float_res, f_fetched]);
                    w.op(OP_BRANCH, &[inner_merge]);

                    w.op(OP_LABEL, &[inner_merge]);
                    let non_uint_res = w.id();
                    w.op(
                        OP_PHI,
                        &[u4, non_uint_res, sint_res, sint_bb, float_res, float_bb],
                    );
                    w.op(OP_BRANCH, &[outer_merge]);

                    w.op(OP_LABEL, &[outer_merge]);
                    let out = w.id();
                    w.op(
                        OP_PHI,
                        &[u4, out, uint_res, uint_bb, non_uint_res, inner_merge],
                    );
                    (out, outer_merge)
                };

                if let Some(storage_ids) = helper.storage {
                    let is_storage = is_storage.expect("storage flag from null guard");
                    let storage_bb = w.id();
                    let sampled_bb = w.id();
                    let merge = w.id();
                    w.op(OP_SELECTION_MERGE, &[merge, 0]);
                    w.op(OP_BRANCH_CONDITIONAL, &[is_storage, storage_bb, sampled_bb]);

                    w.op(OP_LABEL, &[storage_bb]);
                    let (storage_res, storage_end) = s.emit_storage_format_dispatch(
                        w,
                        helper.slot_param,
                        shape,
                        flags,
                        storage_ids,
                        u4,
                        &|w, _el_ty, _var, _img_ty, loaded, kind| match kind {
                            StorageReadKind::R32Uint | StorageReadKind::UintUnknown => {
                                let read = w.id();
                                w.op(OP_IMAGE_READ, &[u4, read, loaded, clamped_coord]);
                                read
                            }
                            StorageReadKind::Sint => {
                                let read = w.id();
                                w.op(OP_IMAGE_READ, &[i4, read, loaded, clamped_coord]);
                                let cast = w.id();
                                w.op(OP_BITCAST, &[u4, cast, read]);
                                cast
                            }
                            StorageReadKind::Float => {
                                let read = w.id();
                                w.op(OP_IMAGE_READ, &[v4, read, loaded, clamped_coord]);
                                let cast = w.id();
                                w.op(OP_BITCAST, &[u4, cast, read]);
                                cast
                            }
                        },
                    );
                    w.op(OP_BRANCH, &[merge]);

                    w.op(OP_LABEL, &[sampled_bb]);
                    let (sampled_res, sampled_end) = emit_sampled(w);
                    w.op(OP_BRANCH, &[merge]);

                    w.op(OP_LABEL, &[merge]);
                    let out = w.id();
                    w.op(
                        OP_PHI,
                        &[u4, out, storage_res, storage_end, sampled_res, sampled_end],
                    );
                    Ok((out, merge))
                } else {
                    Ok(emit_sampled(w))
                }
            },
        )
    }

    pub(in crate::spirv::emit_stage) fn emit_load_mip_helper(
        &self,
        writer: &mut Writer,
        shape: ImageShape,
        helper: LoadMipHelperIds,
    ) -> Result<(), ShaderError> {
        let u4 = self.uvec4_type.expect("uvec4 for load_mip");
        let i4 = self.ivec4_type.expect("ivec4 for load_mip");
        let v4 = self.texel_type.expect("v4float for load_mip");
        let u4_zero = self.uvec4_zero.expect("uvec4_zero for load_mip");
        let f_images = self.images[shape.index()].expect("load_mip float image");
        let u_images = self.uint_images[shape.index()].expect("load_mip uint image");
        let s_images = self.sint_images[shape.index()].expect("load_mip sint image");
        let c31 = self.constant(Ty::U32, 31, 0)?;
        let spatial = shape.spatial_components();
        let components = shape.components();
        let coord_ty = match components {
            1 => self.u32_type,
            2 => self.uvec2_type.expect("uvec2 for load_mip"),
            _ => self.vec3_type,
        };

        writer.op(
            OP_FUNCTION,
            &[
                u4,
                helper.function,
                self.helper_fn_control(HelperClass::Heavy),
                helper.function_type,
            ],
        );
        let raw_slot = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, raw_slot]);
        let word1 = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, word1]);
        let word3 = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, word3]);
        let raw_coord = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[coord_ty, raw_coord]);
        let mip = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, mip]);

        self.emit_null_guard_fn(
            writer,
            u4,
            raw_slot,
            word3,
            helper.storage.map(|_| word1),
            None,
            |_, _| Ok(u4_zero),
            |s, w, _valid_bb, is_storage| {
                w.op(OP_COPY_OBJECT, &[s.u32_type, helper.slot_param, raw_slot]);
                let flags = s.decode_rsrc_format(w, word1, 0, true)?;

                let emit_sampled = |s: &Self, w: &mut Writer| -> (u32, u32) {
                    let emit_branch = |w: &mut Writer,
                                       bb: u32,
                                       imgs: ImageIds,
                                       loaded: u32,
                                       fetch_ty: u32,
                                       convert: &dyn Fn(&mut Writer, u32) -> u32,
                                       merge: u32|
                     -> u32 {
                        w.op(OP_LABEL, &[bb]);
                        let el = w.id();
                        w.op(
                            OP_ACCESS_CHAIN,
                            &[imgs.element, el, imgs.variable, helper.slot_param],
                        );
                        w.op(OP_LOAD, &[imgs.image, loaded, el]);
                        let levels = w.id();
                        w.op(OP_IMAGE_QUERY_LEVELS, &[s.u32_type, levels, loaded]);
                        let mut inside = s.ult_u32(w, mip, levels);
                        let max_mip = w.id();
                        w.op(OP_I_SUB, &[s.u32_type, max_mip, levels, s.one]);
                        let safe_mip = s.umin_u32(w, mip, max_mip);
                        let size = w.id();
                        w.op(OP_IMAGE_QUERY_SIZE_LOD, &[coord_ty, size, loaded, s.zero]);

                        let mut clamped = Vec::with_capacity(usize::from(components));
                        for i in 0..usize::from(components) {
                            let c = if components == 1 {
                                raw_coord
                            } else {
                                let id = w.id();
                                w.op(OP_COMPOSITE_EXTRACT, &[s.u32_type, id, raw_coord, i as u32]);
                                id
                            };
                            let base_extent = if components == 1 {
                                size
                            } else {
                                let id = w.id();
                                w.op(OP_COMPOSITE_EXTRACT, &[s.u32_type, id, size, i as u32]);
                                id
                            };
                            let dim_extent = if i < spatial {
                                s.mip_spatial_extent(w, base_extent, safe_mip, c31)
                            } else {
                                base_extent
                            };
                            let max_c = w.id();
                            w.op(OP_I_SUB, &[s.u32_type, max_c, dim_extent, s.one]);
                            clamped.push(s.umin_u32(w, c, max_c));
                            let c_ok = s.ult_u32(w, c, dim_extent);
                            inside = s.logical_and(w, inside, c_ok);
                        }

                        let coordinates = s.construct_coord(w, coord_ty, &clamped);
                        let fetched = w.id();
                        w.op(
                            OP_IMAGE_FETCH,
                            &[
                                fetch_ty,
                                fetched,
                                loaded,
                                coordinates,
                                IMAGE_OPERAND_LOD,
                                safe_mip,
                            ],
                        );
                        let texel = convert(w, fetched);
                        let res = w.id();
                        w.op(OP_SELECT, &[u4, res, inside, texel, u4_zero]);
                        w.op(OP_BRANCH, &[merge]);
                        res
                    };

                    let uint_bb = w.id();
                    let non_uint_bb = w.id();
                    let outer_merge = w.id();
                    w.op(OP_SELECTION_MERGE, &[outer_merge, 0]);
                    w.op(
                        OP_BRANCH_CONDITIONAL,
                        &[flags.is_any_uint, uint_bb, non_uint_bb],
                    );

                    let uint_res = emit_branch(
                        w,
                        uint_bb,
                        u_images,
                        helper.uint_image,
                        u4,
                        &|w, fetched| s.swizzle_stencil_uvec4(w, flags.is_stencil, fetched),
                        outer_merge,
                    );

                    w.op(OP_LABEL, &[non_uint_bb]);
                    let sint_bb = w.id();
                    let float_bb = w.id();
                    let inner_merge = w.id();
                    w.op(OP_SELECTION_MERGE, &[inner_merge, 0]);
                    w.op(OP_BRANCH_CONDITIONAL, &[flags.is_sint, sint_bb, float_bb]);

                    let sint_res = emit_branch(
                        w,
                        sint_bb,
                        s_images,
                        helper.sint_image,
                        i4,
                        &|w, fetched| {
                            let id = w.id();
                            w.op(OP_BITCAST, &[u4, id, fetched]);
                            id
                        },
                        inner_merge,
                    );
                    let float_res = emit_branch(
                        w,
                        float_bb,
                        f_images,
                        helper.float_image,
                        v4,
                        &|w, fetched| {
                            let id = w.id();
                            w.op(OP_BITCAST, &[u4, id, fetched]);
                            id
                        },
                        inner_merge,
                    );

                    w.op(OP_LABEL, &[inner_merge]);
                    let non_uint_res = w.id();
                    w.op(
                        OP_PHI,
                        &[u4, non_uint_res, sint_res, sint_bb, float_res, float_bb],
                    );
                    w.op(OP_BRANCH, &[outer_merge]);

                    w.op(OP_LABEL, &[outer_merge]);
                    let out = w.id();
                    w.op(
                        OP_PHI,
                        &[u4, out, uint_res, uint_bb, non_uint_res, inner_merge],
                    );
                    (out, outer_merge)
                };

                if let Some(storage_ids) = helper.storage {
                    let is_storage = is_storage.expect("storage flag from null guard");
                    let storage_bb = w.id();
                    let sampled_bb = w.id();
                    let merge = w.id();
                    w.op(OP_SELECTION_MERGE, &[merge, 0]);
                    w.op(OP_BRANCH_CONDITIONAL, &[is_storage, storage_bb, sampled_bb]);

                    w.op(OP_LABEL, &[storage_bb]);
                    let (storage_res, storage_end) = s.emit_storage_format_dispatch(
                        w,
                        helper.slot_param,
                        shape,
                        flags,
                        storage_ids,
                        u4,
                        &|w, _el_ty, _var, _img_ty, loaded, kind| {
                            let mut inside = w.id();
                            w.op(OP_I_EQUAL, &[s.bool_type, inside, mip, s.zero]);
                            let size = w.id();
                            w.op(OP_IMAGE_QUERY_SIZE, &[coord_ty, size, loaded]);
                            let mut clamped = Vec::with_capacity(usize::from(components));
                            for i in 0..usize::from(components) {
                                let c = if components == 1 {
                                    raw_coord
                                } else {
                                    let id = w.id();
                                    w.op(
                                        OP_COMPOSITE_EXTRACT,
                                        &[s.u32_type, id, raw_coord, i as u32],
                                    );
                                    id
                                };
                                let dim_extent = if components == 1 {
                                    size
                                } else {
                                    let id = w.id();
                                    w.op(OP_COMPOSITE_EXTRACT, &[s.u32_type, id, size, i as u32]);
                                    id
                                };
                                let max_c = w.id();
                                w.op(OP_I_SUB, &[s.u32_type, max_c, dim_extent, s.one]);
                                clamped.push(s.umin_u32(w, c, max_c));
                                let c_ok = s.ult_u32(w, c, dim_extent);
                                inside = s.logical_and(w, inside, c_ok);
                            }
                            let coordinates = s.construct_coord(w, coord_ty, &clamped);
                            let texel = match kind {
                                StorageReadKind::R32Uint | StorageReadKind::UintUnknown => {
                                    let read = w.id();
                                    w.op(OP_IMAGE_READ, &[u4, read, loaded, coordinates]);
                                    read
                                }
                                StorageReadKind::Sint => {
                                    let read = w.id();
                                    w.op(OP_IMAGE_READ, &[i4, read, loaded, coordinates]);
                                    let cast = w.id();
                                    w.op(OP_BITCAST, &[u4, cast, read]);
                                    cast
                                }
                                StorageReadKind::Float => {
                                    let read = w.id();
                                    w.op(OP_IMAGE_READ, &[v4, read, loaded, coordinates]);
                                    let cast = w.id();
                                    w.op(OP_BITCAST, &[u4, cast, read]);
                                    cast
                                }
                            };
                            let res = w.id();
                            w.op(OP_SELECT, &[u4, res, inside, texel, u4_zero]);
                            res
                        },
                    );
                    w.op(OP_BRANCH, &[merge]);

                    w.op(OP_LABEL, &[sampled_bb]);
                    let (sampled_res, sampled_end) = emit_sampled(s, w);
                    w.op(OP_BRANCH, &[merge]);

                    w.op(OP_LABEL, &[merge]);
                    let out = w.id();
                    w.op(
                        OP_PHI,
                        &[u4, out, storage_res, storage_end, sampled_res, sampled_end],
                    );
                    Ok((out, merge))
                } else {
                    Ok(emit_sampled(s, w))
                }
            },
        )
    }
}
