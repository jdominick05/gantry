//! Unorm coordinate normalization, typed sampled-image dispatch, and `OpImageSample*` emission.
use super::*;

impl StageEmit<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn normalize_unorm_coords(
        &self,
        writer: &mut Writer,
        unorm_shape: Option<ImageShape>,
        op: MimgOp,
        loaded_img: u32,
        coord: u32,
        ddx: Option<u32>,
        ddy: Option<u32>,
    ) -> (u32, Option<u32>, Option<u32>) {
        let Some(shape) = unorm_shape else {
            return (coord, ddx, ddy);
        };
        let is_get_lod = matches!(op, MimgOp::GetLod);
        let fdiv = |w: &mut Writer, ty: u32, num: u32, den: u32| {
            let id = w.id();
            w.op(OP_FDIV, &[ty, id, num, den]);
            id
        };
        let extract = |w: &mut Writer, ty: u32, vec: u32, idx: u32| {
            let id = w.id();
            w.op(OP_COMPOSITE_EXTRACT, &[ty, id, vec, idx]);
            id
        };
        let query_size = |w: &mut Writer, size_ty: u32| {
            let id = w.id();
            w.op(
                OP_IMAGE_QUERY_SIZE_LOD,
                &[size_ty, id, loaded_img, self.zero],
            );
            id
        };
        let utof = |w: &mut Writer, f_ty: u32, u_val: u32| {
            let id = w.id();
            w.op(OP_CONVERT_U_TO_F, &[f_ty, id, u_val]);
            id
        };
        match shape {
            ImageShape::D1 => {
                let sz = query_size(writer, self.u32_type);
                let wf = utof(writer, self.f32_type, sz);
                let nc = fdiv(writer, self.f32_type, coord, wf);
                (
                    nc,
                    ddx.map(|g| fdiv(writer, self.f32_type, g, wf)),
                    ddy.map(|g| fdiv(writer, self.f32_type, g, wf)),
                )
            }
            ImageShape::D1Array => {
                let u2 = self.uvec2_type.expect("uvec2 for D1Array unorm");
                let sz = query_size(writer, u2);
                let wu = extract(writer, self.u32_type, sz, 0);
                let wf = utof(writer, self.f32_type, wu);
                let nc = if is_get_lod {
                    fdiv(writer, self.f32_type, coord, wf)
                } else {
                    let v2 = self.v2float_type.expect("v2float for D1Array unorm");
                    let u = extract(writer, self.f32_type, coord, 0);
                    let slice = extract(writer, self.f32_type, coord, 1);
                    let nu = fdiv(writer, self.f32_type, u, wf);
                    self.construct_coord(writer, v2, &[nu, slice])
                };
                (
                    nc,
                    ddx.map(|g| fdiv(writer, self.f32_type, g, wf)),
                    ddy.map(|g| fdiv(writer, self.f32_type, g, wf)),
                )
            }
            ImageShape::D2 => {
                let u2 = self.uvec2_type.expect("uvec2 for D2 unorm");
                let v2 = self.v2float_type.expect("v2float for D2 unorm");
                let sz = query_size(writer, u2);
                let extent_f = utof(writer, v2, sz);
                let nc = fdiv(writer, v2, coord, extent_f);
                (
                    nc,
                    ddx.map(|g| fdiv(writer, v2, g, extent_f)),
                    ddy.map(|g| fdiv(writer, v2, g, extent_f)),
                )
            }
            ImageShape::D2Array => {
                let u3 = self.vec3_type;
                let v2 = self.v2float_type.expect("v2float for D2Array unorm");
                let sz = query_size(writer, u3);
                let wu = extract(writer, self.u32_type, sz, 0);
                let hu = extract(writer, self.u32_type, sz, 1);
                let wf = utof(writer, self.f32_type, wu);
                let hf = utof(writer, self.f32_type, hu);
                let wh_f = self.construct_coord(writer, v2, &[wf, hf]);
                let nc = if is_get_lod {
                    fdiv(writer, v2, coord, wh_f)
                } else {
                    let v3 = self.v3float_type.expect("v3float for D2Array unorm");
                    let u = extract(writer, self.f32_type, coord, 0);
                    let v = extract(writer, self.f32_type, coord, 1);
                    let slice = extract(writer, self.f32_type, coord, 2);
                    let nu = fdiv(writer, self.f32_type, u, wf);
                    let nv = fdiv(writer, self.f32_type, v, hf);
                    self.construct_coord(writer, v3, &[nu, nv, slice])
                };
                (
                    nc,
                    ddx.map(|g| fdiv(writer, v2, g, wh_f)),
                    ddy.map(|g| fdiv(writer, v2, g, wh_f)),
                )
            }
            ImageShape::D3 => {
                let u3 = self.vec3_type;
                let v3 = self.v3float_type.expect("v3float for D3 unorm");
                let sz = query_size(writer, u3);
                let extent_f = utof(writer, v3, sz);
                let nc = fdiv(writer, v3, coord, extent_f);
                (
                    nc,
                    ddx.map(|g| fdiv(writer, v3, g, extent_f)),
                    ddy.map(|g| fdiv(writer, v3, g, extent_f)),
                )
            }
            ImageShape::Cube | ImageShape::CubeArray => unreachable!("cube unorm is refused"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_typed_sampled_image_branch(
        &self,
        writer: &mut Writer,
        op: MimgOp,
        unorm_shape: Option<ImageShape>,
        ret_ty: u32,
        slot_param: u32,
        flags: RsrcFormatFlags,
        loaded_smp: u32,
        sampler_word1: u32,
        coord: u32,
        gather_comp: i32,
        bias: Option<u32>,
        lod: Option<u32>,
        dref: Option<u32>,
        ddx: Option<u32>,
        ddy: Option<u32>,
        min_lod: Option<u32>,
        const_off: Option<u32>,
        gather4_4tap: Option<(ImageShape, Option<u32>)>,
        float_branch: (ImageIds, u32, u32, u32),
        typed_branches: Option<[(ImageIds, u32, u32, u32); 2]>,
        stencil_gather_sampled: Option<u32>,
    ) -> Result<(u32, u32), ShaderError> {
        let load_img = |w: &mut Writer, imgs: ImageIds, loaded_img: u32| {
            let el = w.id();
            w.op(
                OP_ACCESS_CHAIN,
                &[imgs.element, el, imgs.variable, slot_param],
            );
            w.op(OP_LOAD, &[imgs.image, loaded_img, el]);
        };
        let load_and_sample =
            |w: &mut Writer,
             (imgs, loaded_img, sampled_id, sampled_ty): (ImageIds, u32, u32, u32)| {
                load_img(w, imgs, loaded_img);
                w.op(
                    OP_SAMPLED_IMAGE,
                    &[sampled_ty, sampled_id, loaded_img, loaded_smp],
                );
            };

        if matches!(op, MimgOp::Sample(m) | MimgOp::Gather4(m) if m.compare) {
            let is_int = self.logical_or(writer, flags.is_any_uint, flags.is_sint);
            let int_bb = writer.id();
            let float_bb = writer.id();
            let merge = writer.id();
            writer.op(OP_SELECTION_MERGE, &[merge, 0]);
            writer.op(OP_BRANCH_CONDITIONAL, &[is_int, int_bb, float_bb]);

            writer.op(OP_LABEL, &[int_bb]);
            let zero_val = self.emit_zero_float_ret(writer, ret_ty)?;
            writer.op(OP_BRANCH, &[merge]);

            writer.op(OP_LABEL, &[float_bb]);
            load_and_sample(writer, float_branch);
            let f_val = self.emit_gather4_or_sampled_op(
                writer,
                op,
                unorm_shape,
                gather4_4tap,
                ret_ty,
                float_branch.1,
                float_branch.2,
                coord,
                gather_comp,
                bias,
                lod,
                dref,
                ddx,
                ddy,
                min_lod,
                const_off,
            )?;
            writer.op(OP_BRANCH, &[merge]);

            writer.op(OP_LABEL, &[merge]);
            let res = writer.id();
            writer.op(OP_PHI, &[ret_ty, res, zero_val, int_bb, f_val, float_bb]);
            return Ok((res, merge));
        }

        let [u_branch, s_branch] = typed_branches.expect("typed branches for non-compare sample");
        let is_get_lod = matches!(op, MimgOp::GetLod);

        // Guard `%uint`/`%int` image branches against float-only sampler state
        // (AddressMode::Border, Filter::Linear, max_anisotropy > 1, compare).
        let c_float_only = self.constant(Ty::U32, SAMPLER_FLOAT_ONLY, 0)?;
        let bit = writer.id();
        writer.op(
            OP_BITWISE_AND,
            &[self.u32_type, bit, sampler_word1, c_float_only],
        );
        let sampler_float_only = writer.id();
        writer.op(
            OP_I_NOT_EQUAL,
            &[self.bool_type, sampler_float_only, bit, self.zero],
        );
        let is_typed = self.logical_or(writer, flags.is_any_uint, flags.is_sint);
        let typed_blocked = self.logical_and(writer, is_typed, sampler_float_only);
        let blocked_bb = writer.id();
        let allowed_bb = writer.id();
        let outer_merge = writer.id();
        writer.op(OP_SELECTION_MERGE, &[outer_merge, 0]);
        writer.op(
            OP_BRANCH_CONDITIONAL,
            &[typed_blocked, blocked_bb, allowed_bb],
        );

        writer.op(OP_LABEL, &[blocked_bb]);
        let blocked_val = self.emit_zero_ret(writer, ret_ty)?;
        writer.op(OP_BRANCH, &[outer_merge]);

        writer.op(OP_LABEL, &[allowed_bb]);
        let uint_bb = writer.id();
        let not_uint_bb = writer.id();
        let sint_bb = writer.id();
        let float_bb = writer.id();
        let inner_merge = writer.id();
        let merge = writer.id();

        writer.op(OP_SELECTION_MERGE, &[merge, 0]);
        writer.op(
            OP_BRANCH_CONDITIONAL,
            &[flags.is_any_uint, uint_bb, not_uint_bb],
        );

        writer.op(OP_LABEL, &[uint_bb]);
        let (u_val, u_end_bb) = match op {
            MimgOp::GetLod => {
                load_and_sample(writer, u_branch);
                let (nc, ndx, ndy) = self.normalize_unorm_coords(
                    writer,
                    unorm_shape,
                    op,
                    u_branch.1,
                    coord,
                    ddx,
                    ddy,
                );
                let val = self.emit_sampled_image_op(
                    writer,
                    op,
                    ret_ty,
                    u_branch.2,
                    nc,
                    gather_comp,
                    bias,
                    lod,
                    dref,
                    ndx,
                    ndy,
                    min_lod,
                    const_off,
                )?;
                writer.op(OP_BRANCH, &[merge]);
                (val, uint_bb)
            }
            MimgOp::Sample(_) => {
                load_and_sample(writer, u_branch);
                let (nc, ndx, ndy) = self.normalize_unorm_coords(
                    writer,
                    unorm_shape,
                    op,
                    u_branch.1,
                    coord,
                    ddx,
                    ddy,
                );
                let raw = self.emit_sampled_image_op(
                    writer,
                    op,
                    ret_ty,
                    u_branch.2,
                    nc,
                    gather_comp,
                    bias,
                    lod,
                    dref,
                    ndx,
                    ndy,
                    min_lod,
                    const_off,
                )?;
                let val = self.swizzle_stencil_uvec4(writer, flags.is_stencil, raw);
                writer.op(OP_BRANCH, &[merge]);
                (val, uint_bb)
            }
            MimgOp::Gather4(mods) => {
                let st_bb = writer.id();
                let norm_bb = writer.id();
                let u_merge = writer.id();
                if gather_comp == 1 {
                    let st_sampled_id = stencil_gather_sampled.expect("stencil gather sampled id");
                    load_img(writer, u_branch.0, u_branch.1);
                    let nc = self
                        .normalize_unorm_coords(
                            writer,
                            unorm_shape,
                            op,
                            u_branch.1,
                            coord,
                            ddx,
                            ddy,
                        )
                        .0;
                    writer.op(OP_SELECTION_MERGE, &[u_merge, 0]);
                    writer.op(OP_BRANCH_CONDITIONAL, &[flags.is_stencil, st_bb, norm_bb]);

                    writer.op(OP_LABEL, &[st_bb]);
                    writer.op(
                        OP_SAMPLED_IMAGE,
                        &[u_branch.3, st_sampled_id, u_branch.1, loaded_smp],
                    );
                    let st_val = if let Some((shape, off_p)) = gather4_4tap {
                        self.emit_gather4_4tap(
                            writer,
                            shape,
                            mods,
                            ret_ty,
                            u_branch.1,
                            st_sampled_id,
                            nc,
                            0,
                            lod,
                            dref,
                            off_p,
                        )?
                    } else {
                        self.emit_sampled_image_op(
                            writer,
                            op,
                            ret_ty,
                            st_sampled_id,
                            nc,
                            0,
                            bias,
                            lod,
                            dref,
                            None,
                            None,
                            min_lod,
                            const_off,
                        )?
                    };
                    writer.op(OP_BRANCH, &[u_merge]);

                    writer.op(OP_LABEL, &[norm_bb]);
                    writer.op(
                        OP_SAMPLED_IMAGE,
                        &[u_branch.3, u_branch.2, u_branch.1, loaded_smp],
                    );
                    let norm_val = if let Some((shape, off_p)) = gather4_4tap {
                        self.emit_gather4_4tap(
                            writer,
                            shape,
                            mods,
                            ret_ty,
                            u_branch.1,
                            u_branch.2,
                            nc,
                            1,
                            lod,
                            dref,
                            off_p,
                        )?
                    } else {
                        self.emit_sampled_image_op(
                            writer, op, ret_ty, u_branch.2, nc, 1, bias, lod, dref, None, None,
                            min_lod, const_off,
                        )?
                    };
                    writer.op(OP_BRANCH, &[u_merge]);

                    writer.op(OP_LABEL, &[u_merge]);
                    let u_val = writer.id();
                    writer.op(OP_PHI, &[ret_ty, u_val, st_val, st_bb, norm_val, norm_bb]);
                    writer.op(OP_BRANCH, &[merge]);
                    (u_val, u_merge)
                } else {
                    writer.op(OP_SELECTION_MERGE, &[u_merge, 0]);
                    writer.op(OP_BRANCH_CONDITIONAL, &[flags.is_stencil, st_bb, norm_bb]);

                    writer.op(OP_LABEL, &[st_bb]);
                    let st_val = if gather_comp == 3 {
                        self.construct_coord(writer, ret_ty, &[self.one; 4])
                    } else {
                        self.uvec4_zero.expect("uvec4_zero")
                    };
                    writer.op(OP_BRANCH, &[u_merge]);

                    writer.op(OP_LABEL, &[norm_bb]);
                    load_and_sample(writer, u_branch);
                    let norm_val = self.emit_gather4_or_sampled_op(
                        writer,
                        op,
                        unorm_shape,
                        gather4_4tap,
                        ret_ty,
                        u_branch.1,
                        u_branch.2,
                        coord,
                        gather_comp,
                        bias,
                        lod,
                        dref,
                        ddx,
                        ddy,
                        min_lod,
                        const_off,
                    )?;
                    writer.op(OP_BRANCH, &[u_merge]);

                    writer.op(OP_LABEL, &[u_merge]);
                    let u_val = writer.id();
                    writer.op(OP_PHI, &[ret_ty, u_val, st_val, st_bb, norm_val, norm_bb]);
                    writer.op(OP_BRANCH, &[merge]);
                    (u_val, u_merge)
                }
            }
            _ => unreachable!(),
        };

        writer.op(OP_LABEL, &[not_uint_bb]);
        writer.op(OP_SELECTION_MERGE, &[inner_merge, 0]);
        writer.op(OP_BRANCH_CONDITIONAL, &[flags.is_sint, sint_bb, float_bb]);

        writer.op(OP_LABEL, &[sint_bb]);
        load_and_sample(writer, s_branch);
        let s_val = if is_get_lod {
            let (s_nc, s_ndx, s_ndy) =
                self.normalize_unorm_coords(writer, unorm_shape, op, s_branch.1, coord, ddx, ddy);
            self.emit_sampled_image_op(
                writer,
                op,
                ret_ty,
                s_branch.2,
                s_nc,
                gather_comp,
                bias,
                lod,
                dref,
                s_ndx,
                s_ndy,
                min_lod,
                const_off,
            )?
        } else {
            let i4 = self.ivec4_type.expect("ivec4 for sint sample");
            let raw_s = self.emit_gather4_or_sampled_op(
                writer,
                op,
                unorm_shape,
                gather4_4tap,
                i4,
                s_branch.1,
                s_branch.2,
                coord,
                gather_comp,
                bias,
                lod,
                dref,
                ddx,
                ddy,
                min_lod,
                const_off,
            )?;
            let cast = writer.id();
            writer.op(OP_BITCAST, &[ret_ty, cast, raw_s]);
            cast
        };
        writer.op(OP_BRANCH, &[inner_merge]);

        writer.op(OP_LABEL, &[float_bb]);
        load_and_sample(writer, float_branch);
        let f_val = if is_get_lod {
            let (f_nc, f_ndx, f_ndy) = self.normalize_unorm_coords(
                writer,
                unorm_shape,
                op,
                float_branch.1,
                coord,
                ddx,
                ddy,
            );
            self.emit_sampled_image_op(
                writer,
                op,
                ret_ty,
                float_branch.2,
                f_nc,
                gather_comp,
                bias,
                lod,
                dref,
                f_ndx,
                f_ndy,
                min_lod,
                const_off,
            )?
        } else {
            let v4 = self.texel_type.expect("v4float for float sample");
            let raw_f = self.emit_gather4_or_sampled_op(
                writer,
                op,
                unorm_shape,
                gather4_4tap,
                v4,
                float_branch.1,
                float_branch.2,
                coord,
                gather_comp,
                bias,
                lod,
                dref,
                ddx,
                ddy,
                min_lod,
                const_off,
            )?;
            let cast = writer.id();
            writer.op(OP_BITCAST, &[ret_ty, cast, raw_f]);
            cast
        };
        writer.op(OP_BRANCH, &[inner_merge]);

        writer.op(OP_LABEL, &[inner_merge]);
        let other_val = writer.id();
        writer.op(
            OP_PHI,
            &[ret_ty, other_val, s_val, sint_bb, f_val, float_bb],
        );
        writer.op(OP_BRANCH, &[merge]);

        writer.op(OP_LABEL, &[merge]);
        let dispatch_res = writer.id();
        writer.op(
            OP_PHI,
            &[
                ret_ty,
                dispatch_res,
                u_val,
                u_end_bb,
                other_val,
                inner_merge,
            ],
        );
        writer.op(OP_BRANCH, &[outer_merge]);

        writer.op(OP_LABEL, &[outer_merge]);
        let res = writer.id();
        writer.op(
            OP_PHI,
            &[ret_ty, res, blocked_val, blocked_bb, dispatch_res, merge],
        );
        Ok((res, outer_merge))
    }

    pub(super) fn emit_sampled_image_op(
        &self,
        writer: &mut Writer,
        op: MimgOp,
        ret_ty: u32,
        sampled_id: u32,
        coord: u32,
        gather_comp: i32,
        bias: Option<u32>,
        lod: Option<u32>,
        dref: Option<u32>,
        ddx: Option<u32>,
        ddy: Option<u32>,
        min_lod: Option<u32>,
        const_off: Option<u32>,
    ) -> Result<u32, ShaderError> {
        let res = writer.id();
        match op {
            MimgOp::GetLod => {
                writer.op(OP_IMAGE_QUERY_LOD, &[ret_ty, res, sampled_id, coord]);
            }
            MimgOp::Gather4(m) => {
                let mut ops = if m.compare {
                    vec![ret_ty, res, sampled_id, coord, dref.expect("dref")]
                } else {
                    vec![
                        ret_ty,
                        res,
                        sampled_id,
                        coord,
                        self.i32_constants[&gather_comp],
                    ]
                };
                if let Some(cid) = const_off {
                    ops.extend([IMAGE_OPERAND_CONST_OFFSET, cid]);
                }
                let spirv_op = if m.compare {
                    OP_IMAGE_DREF_GATHER
                } else {
                    OP_IMAGE_GATHER
                };
                writer.op(spirv_op, &ops);
            }
            MimgOp::Sample(m) => {
                let use_implicit = m.is_implicit_lod() && self.stage == Stage::Fragment;
                let mut mask = 0u32;
                let mut op_ids = Vec::new();
                if m.bias {
                    mask |= IMAGE_OPERAND_BIAS;
                    op_ids.push(bias.expect("bias"));
                }
                if m.lod || m.lod_zero || (m.is_implicit_lod() && !use_implicit) {
                    mask |= IMAGE_OPERAND_LOD;
                    op_ids.push(if m.lod {
                        lod.expect("lod")
                    } else {
                        self.constant(Ty::F32, 0, 0)?
                    });
                }
                if m.grad {
                    mask |= IMAGE_OPERAND_GRAD;
                    op_ids.push(ddx.expect("ddx"));
                    op_ids.push(ddy.expect("ddy"));
                }
                if let Some(cid) = const_off {
                    mask |= IMAGE_OPERAND_CONST_OFFSET;
                    op_ids.push(cid);
                }
                if m.clamp {
                    mask |= IMAGE_OPERAND_MIN_LOD;
                    op_ids.push(min_lod.expect("min_lod"));
                }
                let mut ops = vec![ret_ty, res, sampled_id, coord];
                if let Some(dref_val) = dref {
                    ops.push(dref_val);
                }
                if mask != 0 {
                    ops.push(mask);
                    ops.extend_from_slice(&op_ids);
                }
                let spirv_op = match (use_implicit, m.compare) {
                    (true, false) => OP_IMAGE_SAMPLE_IMPLICIT_LOD,
                    (false, false) => OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                    (true, true) => OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD,
                    (false, true) => OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD,
                };
                writer.op(spirv_op, &ops);
            }
            _ => unreachable!(),
        }
        Ok(res)
    }
}
