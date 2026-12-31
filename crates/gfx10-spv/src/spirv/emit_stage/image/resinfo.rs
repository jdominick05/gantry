//! `image_get_resinfo`, storage-image format dispatch, and cube/non-cube resinfo helpers.
use super::*;

impl StageEmit<'_> {
    pub(in crate::spirv::emit_stage) fn emit_cube_resinfo_helper(
        &self,
        writer: &mut Writer,
        helper: CubeResinfoHelperIds,
    ) -> Result<(), ShaderError> {
        let u4 = self.uvec4_type.expect("uvec4 for cube resinfo");
        let u3 = self.vec3_type;
        let u2 = self.uvec2_type.expect("uvec2 for cube resinfo");
        let f_cube = self.images[ImageShape::Cube.index()].expect("cube image");
        let u_cube = self.uint_images[ImageShape::Cube.index()].expect("uint cube image");
        let s_cube = self.sint_images[ImageShape::Cube.index()].expect("sint cube image");
        let f_arr = self.images[ImageShape::CubeArray.index()].expect("cube array image");
        let u_arr = self.uint_images[ImageShape::CubeArray.index()].expect("uint cube array image");
        let s_arr = self.sint_images[ImageShape::CubeArray.index()].expect("sint cube array image");
        let one = self.one;
        let zero = self.zero;
        let c31 = self.constant(Ty::U32, 31, 0)?;
        let six = self.constant(Ty::U32, 6, 0)?;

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
        let mip = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, mip]);
        let is_array = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.bool_type, is_array]);

        self.emit_null_guard_fn(
            writer,
            u4,
            raw_slot,
            word3,
            None,
            None,
            |s, w| Ok(s.construct_coord(w, u4, &[zero, zero, zero, zero])),
            |s, w, _valid_bb, _is_storage| {
                w.op(OP_COPY_OBJECT, &[s.u32_type, helper.slot_param, raw_slot]);
                let flags = s.decode_rsrc_format(w, word1, 0, true)?;

                let emit_leaf = |w: &mut Writer,
                                 bb: u32,
                                 imgs: ImageIds,
                                 loaded: u32,
                                 sz_ty: u32,
                                 has_z: bool,
                                 merge: u32| {
                    w.op(OP_LABEL, &[bb]);
                    let el = w.id();
                    w.op(
                        OP_ACCESS_CHAIN,
                        &[imgs.element, el, imgs.variable, helper.slot_param],
                    );
                    w.op(OP_LOAD, &[imgs.image, loaded, el]);
                    let levels = w.id();
                    w.op(OP_IMAGE_QUERY_LEVELS, &[s.u32_type, levels, loaded]);
                    let mip_ok = s.ult_u32(w, mip, levels);
                    let max_mip = w.id();
                    w.op(OP_I_SUB, &[s.u32_type, max_mip, levels, one]);
                    let safe_mip = s.umin_u32(w, mip, max_mip);
                    let sz = w.id();
                    w.op(OP_IMAGE_QUERY_SIZE_LOD, &[sz_ty, sz, loaded, zero]);
                    let ex = |w: &mut Writer, idx: u32| {
                        let id = w.id();
                        w.op(OP_COMPOSITE_EXTRACT, &[s.u32_type, id, sz, idx]);
                        id
                    };
                    let w_base = ex(w, 0);
                    let h_base = ex(w, 1);
                    let width = s.mip_spatial_extent(w, w_base, safe_mip, c31);
                    let h = s.mip_spatial_extent(w, h_base, safe_mip, c31);
                    let z = if has_z {
                        let cubes = ex(w, 2);
                        let faces = w.id();
                        w.op(OP_I_MUL, &[s.u32_type, faces, cubes, six]);
                        faces
                    } else {
                        six
                    };
                    let valid = s.construct_coord(w, u4, &[width, h, z, levels]);
                    let oob = s.construct_coord(w, u4, &[zero, zero, zero, levels]);
                    let res = w.id();
                    w.op(OP_SELECT, &[u4, res, mip_ok, valid, oob]);
                    w.op(OP_BRANCH, &[merge]);
                    res
                };

                let emit_pair = |w: &mut Writer,
                                 entry_bb: Option<u32>,
                                 cube_imgs: ImageIds,
                                 cube_loaded: u32,
                                 arr_imgs: ImageIds,
                                 arr_loaded: u32,
                                 outer_target: u32|
                 -> (u32, u32) {
                    if let Some(bb) = entry_bb {
                        w.op(OP_LABEL, &[bb]);
                    }
                    let arr_bb = w.id();
                    let cube_bb = w.id();
                    let pair_merge = w.id();
                    w.op(OP_SELECTION_MERGE, &[pair_merge, 0]);
                    w.op(OP_BRANCH_CONDITIONAL, &[is_array, arr_bb, cube_bb]);
                    let arr_res = emit_leaf(w, arr_bb, arr_imgs, arr_loaded, u3, true, pair_merge);
                    let cube_res =
                        emit_leaf(w, cube_bb, cube_imgs, cube_loaded, u2, false, pair_merge);
                    w.op(OP_LABEL, &[pair_merge]);
                    let res = w.id();
                    w.op(OP_PHI, &[u4, res, arr_res, arr_bb, cube_res, cube_bb]);
                    w.op(OP_BRANCH, &[outer_target]);
                    (res, pair_merge)
                };

                let uint_bb = w.id();
                let non_uint_bb = w.id();
                let outer_merge = w.id();
                w.op(OP_SELECTION_MERGE, &[outer_merge, 0]);
                w.op(
                    OP_BRANCH_CONDITIONAL,
                    &[flags.is_any_uint, uint_bb, non_uint_bb],
                );

                let (uint_res, uint_end) = emit_pair(
                    w,
                    Some(uint_bb),
                    u_cube,
                    helper.uint_cube_image,
                    u_arr,
                    helper.uint_arr_image,
                    outer_merge,
                );

                w.op(OP_LABEL, &[non_uint_bb]);
                let sint_bb = w.id();
                let float_bb = w.id();
                let inner_merge = w.id();
                w.op(OP_SELECTION_MERGE, &[inner_merge, 0]);
                w.op(OP_BRANCH_CONDITIONAL, &[flags.is_sint, sint_bb, float_bb]);

                let (sint_res, sint_end) = emit_pair(
                    w,
                    Some(sint_bb),
                    s_cube,
                    helper.sint_cube_image,
                    s_arr,
                    helper.sint_arr_image,
                    inner_merge,
                );
                let (float_res, float_end) = emit_pair(
                    w,
                    Some(float_bb),
                    f_cube,
                    helper.cube_image,
                    f_arr,
                    helper.arr_image,
                    inner_merge,
                );

                w.op(OP_LABEL, &[inner_merge]);
                let non_uint_res = w.id();
                w.op(
                    OP_PHI,
                    &[u4, non_uint_res, sint_res, sint_end, float_res, float_end],
                );
                w.op(OP_BRANCH, &[outer_merge]);

                w.op(OP_LABEL, &[outer_merge]);
                let out = w.id();
                w.op(
                    OP_PHI,
                    &[u4, out, uint_res, uint_end, non_uint_res, inner_merge],
                );
                Ok((out, outer_merge))
            },
        )
    }

    pub(super) fn decode_is_storage_image(
        &self,
        writer: &mut Writer,
        word1: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let mask = self.constant(Ty::U32, STORAGE_IMAGE_FLAG, offset)?;
        let masked = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, masked, word1, mask]);
        let is_storage = writer.id();
        writer.op(
            OP_I_NOT_EQUAL,
            &[self.bool_type, is_storage, masked, self.zero],
        );
        Ok(is_storage)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_storage_format_dispatch(
        &self,
        writer: &mut Writer,
        slot_param: u32,
        shape: ImageShape,
        flags: RsrcFormatFlags,
        loaded_ids: StorageHelperImageIds,
        u4: u32,
        emit_case: &dyn Fn(&mut Writer, u32, u32, u32, u32, StorageReadKind) -> u32,
    ) -> (u32, u32) {
        let i = shape.index();
        let f_st = self.storage[i].expect("float storage image");
        let r_st = self.atomic_images[i].expect("r32ui storage image");
        let u_st = self.uint_unknown_storage[i].expect("uint unknown storage image");
        let s_st = self.sint_storage[i].expect("sint storage image");

        let r32ui_bb = writer.id();
        let not_r32ui_bb = writer.id();
        let outer_merge = writer.id();
        writer.op(OP_SELECTION_MERGE, &[outer_merge, 0]);
        writer.op(
            OP_BRANCH_CONDITIONAL,
            &[flags.is_r32ui, r32ui_bb, not_r32ui_bb],
        );

        writer.op(OP_LABEL, &[r32ui_bb]);
        let r_el = writer.id();
        writer.op(
            OP_ACCESS_CHAIN,
            &[r_st.element, r_el, r_st.variable, slot_param],
        );
        writer.op(OP_LOAD, &[r_st.image, loaded_ids.r32ui_image, r_el]);
        let r_res = emit_case(
            writer,
            r_st.element,
            r_st.variable,
            r_st.image,
            loaded_ids.r32ui_image,
            StorageReadKind::R32Uint,
        );
        writer.op(OP_BRANCH, &[outer_merge]);

        writer.op(OP_LABEL, &[not_r32ui_bb]);
        let uint_unk_bb = writer.id();
        let not_uint_bb = writer.id();
        let mid_merge = writer.id();
        writer.op(OP_SELECTION_MERGE, &[mid_merge, 0]);
        writer.op(
            OP_BRANCH_CONDITIONAL,
            &[flags.is_uint_unknown, uint_unk_bb, not_uint_bb],
        );

        writer.op(OP_LABEL, &[uint_unk_bb]);
        let u_el = writer.id();
        writer.op(
            OP_ACCESS_CHAIN,
            &[u_st.element, u_el, u_st.variable, slot_param],
        );
        writer.op(OP_LOAD, &[u_st.image, loaded_ids.uint_unknown_image, u_el]);
        let u_res = emit_case(
            writer,
            u_st.element,
            u_st.variable,
            u_st.image,
            loaded_ids.uint_unknown_image,
            StorageReadKind::UintUnknown,
        );
        writer.op(OP_BRANCH, &[mid_merge]);

        writer.op(OP_LABEL, &[not_uint_bb]);
        let sint_bb = writer.id();
        let float_bb = writer.id();
        let inner_merge = writer.id();
        writer.op(OP_SELECTION_MERGE, &[inner_merge, 0]);
        writer.op(OP_BRANCH_CONDITIONAL, &[flags.is_sint, sint_bb, float_bb]);

        writer.op(OP_LABEL, &[sint_bb]);
        let s_el = writer.id();
        writer.op(
            OP_ACCESS_CHAIN,
            &[s_st.element, s_el, s_st.variable, slot_param],
        );
        writer.op(OP_LOAD, &[s_st.image, loaded_ids.sint_image, s_el]);
        let s_res = emit_case(
            writer,
            s_st.element,
            s_st.variable,
            s_st.image,
            loaded_ids.sint_image,
            StorageReadKind::Sint,
        );
        writer.op(OP_BRANCH, &[inner_merge]);

        writer.op(OP_LABEL, &[float_bb]);
        let f_el = writer.id();
        writer.op(
            OP_ACCESS_CHAIN,
            &[f_st.element, f_el, f_st.variable, slot_param],
        );
        writer.op(OP_LOAD, &[f_st.image, loaded_ids.float_image, f_el]);
        let f_res = emit_case(
            writer,
            f_st.element,
            f_st.variable,
            f_st.image,
            loaded_ids.float_image,
            StorageReadKind::Float,
        );
        writer.op(OP_BRANCH, &[inner_merge]);

        writer.op(OP_LABEL, &[inner_merge]);
        let sf_res = writer.id();
        writer.op(OP_PHI, &[u4, sf_res, s_res, sint_bb, f_res, float_bb]);
        writer.op(OP_BRANCH, &[mid_merge]);

        writer.op(OP_LABEL, &[mid_merge]);
        let not_r_res = writer.id();
        writer.op(
            OP_PHI,
            &[u4, not_r_res, u_res, uint_unk_bb, sf_res, inner_merge],
        );
        writer.op(OP_BRANCH, &[outer_merge]);

        writer.op(OP_LABEL, &[outer_merge]);
        let out = writer.id();
        writer.op(OP_PHI, &[u4, out, r_res, r32ui_bb, not_r_res, mid_merge]);
        (out, outer_merge)
    }

    pub(in crate::spirv::emit_stage) fn emit_noncube_resinfo_helper(
        &self,
        writer: &mut Writer,
        shape: ImageShape,
        helper: NonCubeResinfoHelperIds,
    ) -> Result<(), ShaderError> {
        let u4 = self.uvec4_type.expect("uvec4 for resinfo");
        let f_images = self.images[shape.index()].expect("resinfo float image");
        let u_images = self.uint_images[shape.index()].expect("resinfo uint image");
        let s_images = self.sint_images[shape.index()].expect("resinfo sint image");
        let components = shape.components();
        let size_type = match components {
            1 => self.u32_type,
            2 => self.uvec2_type.expect("uvec2 for resinfo"),
            _ => self.vec3_type,
        };
        let zero = self.zero;
        let c31 = self.constant(Ty::U32, 31, 0)?;
        let spatial = shape.spatial_components();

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
        let mip = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, mip]);

        self.emit_null_guard_fn(
            writer,
            u4,
            raw_slot,
            word3,
            helper.storage.map(|_| word1),
            None,
            |s, w| Ok(s.construct_coord(w, u4, &[zero, zero, zero, zero])),
            |s, w, _valid_bb, is_storage| {
                w.op(OP_COPY_OBJECT, &[s.u32_type, helper.slot_param, raw_slot]);
                let flags = s.decode_rsrc_format(w, word1, 0, true)?;

                let emit_sampled = |s: &Self, w: &mut Writer| -> (u32, u32) {
                    let emit_branch =
                        |w: &mut Writer, bb: u32, imgs: ImageIds, loaded: u32, merge: u32| -> u32 {
                            w.op(OP_LABEL, &[bb]);
                            let el = w.id();
                            w.op(
                                OP_ACCESS_CHAIN,
                                &[imgs.element, el, imgs.variable, helper.slot_param],
                            );
                            w.op(OP_LOAD, &[imgs.image, loaded, el]);
                            let levels = w.id();
                            w.op(OP_IMAGE_QUERY_LEVELS, &[s.u32_type, levels, loaded]);
                            let mip_ok = s.ult_u32(w, mip, levels);
                            let max_mip = w.id();
                            w.op(OP_I_SUB, &[s.u32_type, max_mip, levels, s.one]);
                            let safe_mip = s.umin_u32(w, mip, max_mip);
                            let sz = w.id();
                            w.op(OP_IMAGE_QUERY_SIZE_LOD, &[size_type, sz, loaded, zero]);

                            let mut cols = [zero, zero, zero, levels];
                            for (i, item) in
                                cols.iter_mut().take(usize::from(components)).enumerate()
                            {
                                let raw = if components == 1 {
                                    sz
                                } else {
                                    let id = w.id();
                                    w.op(OP_COMPOSITE_EXTRACT, &[s.u32_type, id, sz, i as u32]);
                                    id
                                };
                                let extent = if i < spatial {
                                    s.mip_spatial_extent(w, raw, safe_mip, c31)
                                } else {
                                    raw
                                };
                                let gated = w.id();
                                w.op(OP_SELECT, &[s.u32_type, gated, mip_ok, extent, zero]);
                                *item = gated;
                            }
                            let res = s.construct_coord(w, u4, &cols);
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

                    let uint_res =
                        emit_branch(w, uint_bb, u_images, helper.uint_image, outer_merge);

                    w.op(OP_LABEL, &[non_uint_bb]);
                    let sint_bb = w.id();
                    let float_bb = w.id();
                    let inner_merge = w.id();
                    w.op(OP_SELECTION_MERGE, &[inner_merge, 0]);
                    w.op(OP_BRANCH_CONDITIONAL, &[flags.is_sint, sint_bb, float_bb]);

                    let sint_res =
                        emit_branch(w, sint_bb, s_images, helper.sint_image, inner_merge);
                    let float_res =
                        emit_branch(w, float_bb, f_images, helper.float_image, inner_merge);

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
                        &|w, _el_ty, _var, _img_ty, loaded, _kind| {
                            let mip_ok = w.id();
                            w.op(OP_I_EQUAL, &[s.bool_type, mip_ok, mip, zero]);
                            let sz = w.id();
                            w.op(OP_IMAGE_QUERY_SIZE, &[size_type, sz, loaded]);
                            let mut cols = [zero, zero, zero, s.one];
                            for (i, item) in
                                cols.iter_mut().take(usize::from(components)).enumerate()
                            {
                                let raw = if components == 1 {
                                    sz
                                } else {
                                    let id = w.id();
                                    w.op(OP_COMPOSITE_EXTRACT, &[s.u32_type, id, sz, i as u32]);
                                    id
                                };
                                let gated = w.id();
                                w.op(OP_SELECT, &[s.u32_type, gated, mip_ok, raw, zero]);
                                *item = gated;
                            }
                            s.construct_coord(w, u4, &cols)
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

    pub(super) fn image_get_resinfo(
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
        check_image_common_flags(
            *dmask, true, *r128, *d16, false, *tfe, *lwe, cache.slc, offset,
        )?;
        if self.masked_image_refused(site, inst, true) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "masked image load",
            });
        }
        let regs = flatten_image_addr(addr, 1, offset)?;
        let mip = self.unpack_u32_list(writer, defined, inst, &regs, 1, *a16, offset)?[0];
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
        if inst.writes.len() != dmask.count_ones() as usize {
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

        let res = writer.id();
        if u32::from(*dim) == IMAGE_DIM_CUBE {
            let helper = self.cube_resinfo_helper.ok_or(ShaderError::Unsupported {
                offset,
                what: "image set",
            })?;
            let is_array = self.is_cube_array_word3(writer, word3, offset)?;
            let u4 = self.uvec4_type.expect("uvec4 for cube resinfo");
            writer.op(
                OP_FUNCTION_CALL,
                &[u4, res, helper.function, gated_slot, word1, word3, mip, is_array],
            );
        } else {
            let Some(shape) = ImageShape::from_mimg_dim(*dim) else {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: image_dim_refusal(*dim),
                });
            };
            let helper =
                self.noncube_resinfo_helpers[shape.index()].ok_or(ShaderError::Unsupported {
                    offset,
                    what: "image set",
                })?;
            // A module declares `uvec4` for a resinfo that it can emit, so the dimensions that
            // are refused above must not ask for it.
            let u4 = self.uvec4_type.expect("uvec4 for resinfo");
            writer.op(
                OP_FUNCTION_CALL,
                &[u4, res, helper.function, gated_slot, word1, word3, mip],
            );
        }
        let mut cols = [self.zero; 4];
        for (i, item) in cols.iter_mut().enumerate() {
            let id = writer.id();
            writer.op(OP_COMPOSITE_EXTRACT, &[self.u32_type, id, res, i as u32]);
            *item = id;
        }

        let channels = (0..4usize).filter(|&ch| (*dmask >> ch) & 1 != 0);
        for (channel, &(_, value)) in channels.zip(inst.writes.iter()) {
            if !self.uses_exec {
                self.copy_value(writer, value, cols[channel], Ty::U32, offset)?;
            }
            self.finish_vector_pc_safe(writer, defined, inst, value, cols[channel], Ty::U32)?;
        }
        Ok(())
    }
}
