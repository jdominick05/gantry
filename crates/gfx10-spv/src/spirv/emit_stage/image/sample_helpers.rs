//! Null-descriptor guard and non-cube/cube sample helper functions.
use super::*;

impl StageEmit<'_> {
    /// Guard an image helper function against null, out-of-range, or non-T#
    /// descriptors (the helper returns zero without indexing any descriptor
    /// array).
    ///
    /// - Image slot: unsigned `(slot - 1) < (count - 1)`, using
    ///   `STORAGE_IMAGE_SLOTS - 1` when `storage_word1` indicates a storage
    ///   image and `IMAGE_SLOTS - 1` otherwise.
    /// - T# type: `word3 >= 0x8000_0000` (GFX10 `TYPE` bits 31:28 >= 8; buffer
    ///   descriptors and unwritten heap records have bit 31 clear).
    /// - Sampler slot (when `sampler_param` is `Some`): `sampler < SAMPLER_SLOTS`
    ///   (slot 0 stays valid per RFC 0013 section 7.3's point/clamp sentinel).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_null_guard_fn<N, V>(
        &self,
        writer: &mut Writer,
        ret_ty: u32,
        slot_param: u32,
        word3_param: u32,
        storage_word1: Option<u32>,
        sampler_param: Option<u32>,
        emit_null: N,
        emit_valid: V,
    ) -> Result<(), ShaderError>
    where
        N: FnOnce(&Self, &mut Writer) -> Result<u32, ShaderError>,
        V: FnOnce(&Self, &mut Writer, u32, Option<u32>) -> Result<(u32, u32), ShaderError>,
    {
        let entry = writer.id();
        writer.op(OP_LABEL, &[entry]);
        let (is_storage, slot_ok) = if let Some(word1) = storage_word1 {
            let is_storage = self.decode_is_storage_image(writer, word1, 0)?;
            let storage_limit =
                self.constant(Ty::U32, TextureReflection::STORAGE_IMAGE_SLOTS - 1, 0)?;
            let sampled_limit =
                self.constant(Ty::U32, TextureReflection::IMAGE_SLOTS - 1, 0)?;
            let limit = self.select(
                writer,
                self.u32_type,
                is_storage,
                storage_limit,
                sampled_limit,
            );
            let sub = writer.id();
            writer.op(OP_I_SUB, &[self.u32_type, sub, slot_param, self.one]);
            (Some(is_storage), self.ult_u32(writer, sub, limit))
        } else {
            (
                None,
                self.slot_in_nonzero_range(
                    writer,
                    slot_param,
                    TextureReflection::IMAGE_SLOTS - 1,
                    0,
                )?,
            )
        };
        let tsharp_ok = self.is_tsharp_word3(writer, word3_param, 0)?;
        let mut cond = self.logical_and(writer, slot_ok, tsharp_ok);
        if let Some(sp) = sampler_param {
            let smp_limit = self.constant(Ty::U32, TextureReflection::SAMPLER_SLOTS, 0)?;
            let smp_ok = self.ult_u32(writer, sp, smp_limit);
            cond = self.logical_and(writer, cond, smp_ok);
        }
        let valid_bb = writer.id();
        let null_bb = writer.id();
        let top_merge = writer.id();
        writer.op(OP_SELECTION_MERGE, &[top_merge, 0]);
        writer.op(OP_BRANCH_CONDITIONAL, &[cond, valid_bb, null_bb]);

        writer.op(OP_LABEL, &[null_bb]);
        let null_val = emit_null(self, writer)?;
        writer.op(OP_BRANCH, &[top_merge]);

        writer.op(OP_LABEL, &[valid_bb]);
        let (valid_val, valid_end_bb) = emit_valid(self, writer, valid_bb, is_storage)?;
        writer.op(OP_BRANCH, &[top_merge]);

        writer.op(OP_LABEL, &[top_merge]);
        let out = writer.id();
        writer.op(
            OP_PHI,
            &[ret_ty, out, null_val, null_bb, valid_val, valid_end_bb],
        );
        writer.op(OP_RETURN_VALUE, &[out]);
        writer.op(OP_FUNCTION_END, &[]);
        Ok(())
    }

    pub(super) fn emit_zero_float_ret(
        &self,
        writer: &mut Writer,
        ret_ty: u32,
    ) -> Result<u32, ShaderError> {
        let fzero = self.constant(Ty::F32, 0, 0)?;
        if ret_ty == self.f32_type {
            return Ok(fzero);
        }
        let count = if Some(ret_ty) == self.v2float_type {
            2
        } else {
            4
        };
        let vals = vec![fzero; count];
        Ok(self.construct_coord(writer, ret_ty, &vals))
    }

    pub(super) fn emit_zero_ret(
        &self,
        writer: &mut Writer,
        ret_ty: u32,
    ) -> Result<u32, ShaderError> {
        if Some(ret_ty) == self.uvec4_type {
            return Ok(self.uvec4_zero.expect("uvec4_zero"));
        }
        self.emit_zero_float_ret(writer, ret_ty)
    }

    pub(in crate::spirv::emit_stage) fn emit_noncube_sample_helper(
        &self,
        writer: &mut Writer,
        key: SampleHelperKey,
        sample: SampleIds,
    ) -> Result<(), ShaderError> {
        let idx = key.shape.index();
        let images = self.images[idx].expect("sample image");
        let uint_images = self.uint_images[idx].expect("uint sample image");
        let sint_images = self.sint_images[idx].expect("sint sample image");
        let samplers = self.samplers.expect("samplers");
        let (sampled_ty, sample_coord_ty) = samplers.sampled[idx].expect("sampled");
        let uint_sampled_ty = samplers.uint_sampled[idx].expect("uint sampled");
        let sint_sampled_ty = samplers.sint_sampled[idx].expect("sint sampled");
        let ret_ty = match key.op {
            MimgOp::GetLod => self.v2float_type.expect("v2float for get_lod"),
            MimgOp::Sample(m) if m.compare => self.f32_type,
            MimgOp::Gather4(m) if m.compare => self.texel_type.expect("v4float for compare gather"),
            _ => self.uvec4_type.expect("uvec4 for sample"),
        };
        let coord_ty = if matches!(key.op, MimgOp::GetLod) {
            match key.shape.query_lod_components() {
                1 => self.f32_type,
                2 => self.v2float_type.expect("v2float for query_lod"),
                _ => self.v3float_type.expect("v3float for query_lod"),
            }
        } else {
            sample_coord_ty
        };

        writer.op(
            OP_FUNCTION,
            &[
                ret_ty,
                sample.function,
                self.helper_fn_control(HelperClass::Heavy),
                sample.function_type,
            ],
        );
        let raw_slot = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, raw_slot]);
        let word1 = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, word1]);
        let word3 = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, word3]);
        let raw_sampler = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, raw_sampler]);
        let sampler_word1 = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, sampler_word1]);
        let coord = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[coord_ty, coord]);

        let (mut bias_p, mut lod_p, mut dref_p, mut ddx_p, mut ddy_p, mut min_lod_p, mut offset_p) =
            (None, None, None, None, None, None, None);
        let mut param = |ty: u32| {
            let id = writer.id();
            writer.op(OP_FUNCTION_PARAMETER, &[ty, id]);
            id
        };
        match key.op {
            MimgOp::Sample(m) => {
                if m.bias {
                    bias_p = Some(param(self.f32_type));
                }
                if m.lod {
                    lod_p = Some(param(self.f32_type));
                }
                if m.compare {
                    dref_p = Some(param(self.f32_type));
                }
                if m.grad {
                    let g_ty = match key.shape.grad_components() {
                        1 => self.f32_type,
                        2 => self.v2float_type.expect("v2float grad"),
                        _ => self.v3float_type.expect("v3float grad"),
                    };
                    ddx_p = Some(param(g_ty));
                    ddy_p = Some(param(g_ty));
                }
                if m.clamp {
                    min_lod_p = Some(param(self.f32_type));
                }
            }
            MimgOp::Gather4(m) => {
                if m.compare {
                    dref_p = Some(param(self.f32_type));
                }
                if key.gather4_4tap {
                    if m.lod {
                        lod_p = Some(param(self.f32_type));
                    }
                    if m.offset {
                        offset_p = Some(param(self.u32_type));
                    }
                }
            }
            _ => {}
        }

        let const_off_id = key
            .const_off
            .map(|xyz| match key.shape.offset_components() {
                1 => self.i32_constants[&xyz[0]],
                2 => self.ivec2_constants[&[xyz[0], xyz[1]]],
                _ => self.ivec3_constants[&xyz],
            });

        self.emit_null_guard_fn(
            writer,
            ret_ty,
            raw_slot,
            word3,
            None,
            Some(raw_sampler),
            |s, w| s.emit_zero_ret(w, ret_ty),
            |s, w, _valid_bb, _is_storage| {
                w.op(OP_COPY_OBJECT, &[s.u32_type, sample.slot_param, raw_slot]);
                w.op(
                    OP_COPY_OBJECT,
                    &[s.u32_type, sample.sampler_param, raw_sampler],
                );
                let flags = s.decode_rsrc_format(w, word1, 0, true)?;
                let sel = w.id();
                w.op(
                    OP_ACCESS_CHAIN,
                    &[
                        samplers.element,
                        sel,
                        samplers.variable,
                        sample.sampler_param,
                    ],
                );
                w.op(OP_LOAD, &[samplers.sampler, sample.sampler, sel]);
                let typed = match (
                    sample.uint_image,
                    sample.uint_sampled,
                    sample.sint_image,
                    sample.sint_sampled,
                ) {
                    (Some(ui), Some(us), Some(si), Some(ss)) => Some([
                        (uint_images, ui, us, uint_sampled_ty),
                        (sint_images, si, ss, sint_sampled_ty),
                    ]),
                    _ => None,
                };
                s.emit_typed_sampled_image_branch(
                    w,
                    key.op,
                    key.unorm.then_some(key.shape),
                    ret_ty,
                    sample.slot_param,
                    flags,
                    sample.sampler,
                    sampler_word1,
                    coord,
                    key.gather_comp,
                    bias_p,
                    lod_p,
                    dref_p,
                    ddx_p,
                    ddy_p,
                    min_lod_p,
                    const_off_id,
                    key.gather4_4tap.then_some((key.shape, offset_p)),
                    (images, sample.image, sample.sampled, sampled_ty),
                    typed,
                    sample.stencil_gather_sampled,
                )
            },
        )
    }

    pub(in crate::spirv::emit_stage) fn emit_cube_sample_helper(
        &self,
        writer: &mut Writer,
        key: CubeSampleHelperKey,
        site: CubeSampleIds,
    ) -> Result<(), ShaderError> {
        let v3 = self.v3float_type.expect("v3float for cube");
        let v4 = self.texel_type.expect("v4float for cube");
        let samplers = self.samplers.expect("samplers for cube");
        let c_idx = ImageShape::Cube.index();
        let a_idx = ImageShape::CubeArray.index();
        let c_images = self.images[c_idx].expect("cube image");
        let u_c_images = self.uint_images[c_idx].expect("uint cube image");
        let s_c_images = self.sint_images[c_idx].expect("sint cube image");
        let a_images = self.images[a_idx].expect("cube array image");
        let u_a_images = self.uint_images[a_idx].expect("uint cube array image");
        let s_a_images = self.sint_images[a_idx].expect("sint cube array image");
        let (c_sampled_ty, _) = samplers.sampled[c_idx].expect("cube sampled");
        let u_c_sampled_ty = samplers.uint_sampled[c_idx].expect("uint cube sampled");
        let s_c_sampled_ty = samplers.sint_sampled[c_idx].expect("sint cube sampled");
        let (a_sampled_ty, _) = samplers.sampled[a_idx].expect("cube array sampled");
        let u_a_sampled_ty = samplers.uint_sampled[a_idx].expect("uint cube array sampled");
        let s_a_sampled_ty = samplers.sint_sampled[a_idx].expect("sint cube array sampled");
        let is_get_lod = matches!(key.op, MimgOp::GetLod);
        let ret_ty = match key.op {
            MimgOp::GetLod => self.v2float_type.expect("v2float for get_lod"),
            MimgOp::Sample(m) if m.compare => self.f32_type,
            MimgOp::Gather4(m) if m.compare => v4,
            _ => self.uvec4_type.expect("uvec4 for cube sample"),
        };

        writer.op(
            OP_FUNCTION,
            &[
                ret_ty,
                site.function,
                self.helper_fn_control(HelperClass::Heavy),
                site.function_type,
            ],
        );
        let raw_slot = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, raw_slot]);
        let word1 = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, word1]);
        let word3 = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, word3]);
        let raw_sampler = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, raw_sampler]);
        let sampler_word1 = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, sampler_word1]);
        let dir = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[v3, dir]);
        let slice = (!is_get_lod).then(|| {
            let id = writer.id();
            writer.op(OP_FUNCTION_PARAMETER, &[self.f32_type, id]);
            id
        });
        let is_array = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.bool_type, is_array]);

        let (mut bias_p, mut lod_p, mut dref_p, mut ddx_p, mut ddy_p, mut min_lod_p) =
            (None, None, None, None, None, None);
        let mut param = |ty: u32| {
            let id = writer.id();
            writer.op(OP_FUNCTION_PARAMETER, &[ty, id]);
            id
        };
        match key.op {
            MimgOp::Sample(m) => {
                if m.bias {
                    bias_p = Some(param(self.f32_type));
                }
                if m.lod {
                    lod_p = Some(param(self.f32_type));
                }
                if m.compare {
                    dref_p = Some(param(self.f32_type));
                }
                if m.grad {
                    ddx_p = Some(param(v3));
                    ddy_p = Some(param(v3));
                }
                if m.clamp {
                    min_lod_p = Some(param(self.f32_type));
                }
            }
            MimgOp::Gather4(m) => {
                if m.compare {
                    dref_p = Some(param(self.f32_type));
                }
            }
            _ => {}
        }

        self.emit_null_guard_fn(
            writer,
            ret_ty,
            raw_slot,
            word3,
            None,
            Some(raw_sampler),
            |s, w| s.emit_zero_ret(w, ret_ty),
            |s, w, _valid_bb, _is_storage| {
                w.op(OP_COPY_OBJECT, &[s.u32_type, site.slot_param, raw_slot]);
                w.op(
                    OP_COPY_OBJECT,
                    &[s.u32_type, site.sampler_param, raw_sampler],
                );
                let flags = s.decode_rsrc_format(w, word1, 0, true)?;
                let arr_bb = w.id();
                let cube_bb = w.id();
                let merge = w.id();
                w.op(OP_SELECTION_MERGE, &[merge, 0]);
                w.op(OP_BRANCH_CONDITIONAL, &[is_array, arr_bb, cube_bb]);

                let emit_branch = |w: &mut Writer,
                                   bb: u32,
                                   loaded_smp: u32,
                                   float_branch: (ImageIds, u32, u32, u32),
                                   typed: Option<[(ImageIds, u32, u32, u32); 2]>,
                                   stencil_gather_sampled: Option<u32>,
                                   arrayed: bool|
                 -> Result<(u32, u32), ShaderError> {
                    w.op(OP_LABEL, &[bb]);
                    let coord = if arrayed && !is_get_lod {
                        let ex = |w: &mut Writer, i: u32| {
                            let id = w.id();
                            w.op(OP_COMPOSITE_EXTRACT, &[s.f32_type, id, dir, i]);
                            id
                        };
                        let (x, y, z) = (ex(w, 0), ex(w, 1), ex(w, 2));
                        s.construct_coord(w, v4, &[x, y, z, slice.expect("slice")])
                    } else {
                        dir
                    };
                    let sel_smp = w.id();
                    w.op(
                        OP_ACCESS_CHAIN,
                        &[
                            samplers.element,
                            sel_smp,
                            samplers.variable,
                            site.sampler_param,
                        ],
                    );
                    w.op(OP_LOAD, &[samplers.sampler, loaded_smp, sel_smp]);

                    let (res, end_bb) = s.emit_typed_sampled_image_branch(
                        w,
                        key.op,
                        None,
                        ret_ty,
                        site.slot_param,
                        flags,
                        loaded_smp,
                        sampler_word1,
                        coord,
                        key.gather_comp,
                        bias_p,
                        lod_p,
                        dref_p,
                        ddx_p,
                        ddy_p,
                        min_lod_p,
                        None,
                        None,
                        float_branch,
                        typed,
                        stencil_gather_sampled,
                    )?;
                    w.op(OP_BRANCH, &[merge]);
                    Ok((res, end_bb))
                };

                let arr_typed = match (
                    site.uint_arr_image,
                    site.uint_arr_sampled,
                    site.sint_arr_image,
                    site.sint_arr_sampled,
                ) {
                    (Some(ui), Some(us), Some(si), Some(ss)) => Some([
                        (u_a_images, ui, us, u_a_sampled_ty),
                        (s_a_images, si, ss, s_a_sampled_ty),
                    ]),
                    _ => None,
                };
                let cube_typed = match (
                    site.uint_cube_image,
                    site.uint_cube_sampled,
                    site.sint_cube_image,
                    site.sint_cube_sampled,
                ) {
                    (Some(ui), Some(us), Some(si), Some(ss)) => Some([
                        (u_c_images, ui, us, u_c_sampled_ty),
                        (s_c_images, si, ss, s_c_sampled_ty),
                    ]),
                    _ => None,
                };

                let (arr_res, arr_end_bb) = emit_branch(
                    w,
                    arr_bb,
                    site.arr_sampler,
                    (a_images, site.arr_image, site.arr_sampled, a_sampled_ty),
                    arr_typed,
                    site.stencil_arr_sampled,
                    true,
                )?;
                let (cube_res, cube_end_bb) = emit_branch(
                    w,
                    cube_bb,
                    site.cube_sampler,
                    (c_images, site.cube_image, site.cube_sampled, c_sampled_ty),
                    cube_typed,
                    site.stencil_cube_sampled,
                    false,
                )?;

                w.op(OP_LABEL, &[merge]);
                let res = w.id();
                w.op(
                    OP_PHI,
                    &[ret_ty, res, arr_res, arr_end_bb, cube_res, cube_end_bb],
                );
                Ok((res, merge))
            },
        )
    }
}
