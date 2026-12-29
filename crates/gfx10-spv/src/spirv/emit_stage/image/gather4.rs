//! Gather4 LOD/offset analysis and 4-tap explicit-LOD gather4 lowering.
use super::*;

/// Returns whether a `image_gather4_l` / `_c_l` / `_l_o` / `_c_l_o` instruction's
/// explicit `lod` VGPR operand is provably constant `+0.0` or `-0.0`, making
/// core SPIR-V `OpImageGather` / `OpImageDrefGather` (mip 0) exact.
pub(in crate::spirv::emit_stage) fn gather4_lod_is_const_zero(
    inst: &Inst,
    shape: ImageShape,
    mods: SampleModifiers,
    a16: bool,
    const_u32: &HashMap<Value, u32>,
) -> bool {
    if !mods.lod || mods.bias || mods.clamp {
        return false;
    }
    let Fields::Image { addr, .. } = &inst.fields else {
        return false;
    };
    let mimg_coords = shape.mimg_coords();
    let whole = u8::from(mods.offset) + u8::from(mods.compare);
    let packed_count = mimg_coords + 1;
    let packed_dwords = if a16 {
        packed_count.div_ceil(2)
    } else {
        packed_count
    };
    let Ok(regs) = flatten_image_addr(addr, whole + packed_dwords, inst.machine.offset) else {
        return false;
    };
    let Some(&lod_reg) = regs.last() else {
        return false;
    };
    let Some(bits) = inst
        .read(Reg::V(lod_reg))
        .and_then(|v| const_u32.get(&v).copied())
    else {
        return false;
    };
    if !a16 {
        bits == 0x0000_0000 || bits == 0x8000_0000
    } else if mimg_coords.is_multiple_of(2) {
        let lo = bits & 0xFFFF;
        lo == 0x0000 || lo == 0x8000
    } else {
        let hi = bits >> 16;
        hi == 0x0000 || hi == 0x8000
    }
}

/// Unpacks a 32-bit packed GFX10 MIMG `offset` word into signed `(x, y, z)`
/// texel offsets (6-bit two's complement values in `[5:0]`, `[13:8]`, `[21:16]`).
pub(in crate::spirv::emit_stage) fn decode_const_image_offset(word: u32) -> [i32; 3] {
    let sx6 = |shift: u32| -> i32 {
        let raw = ((word >> shift) & 0x3F) as i32;
        (raw << 26) >> 26
    };
    [sx6(0), sx6(8), sx6(16)]
}

/// Returns whether a 2D or 2DArray `image_gather4*` site needs the portable
/// 4-tap explicit-LOD lowering instead of core `OpImageGather` / `OpImageDrefGather`.
pub(in crate::spirv::emit_stage) fn gather4_needs_4tap(
    inst: &Inst,
    shape: ImageShape,
    mods: SampleModifiers,
    a16: bool,
    const_u32: &HashMap<Value, u32>,
) -> bool {
    if !matches!(shape, ImageShape::D2 | ImageShape::D2Array) || mods.bias || mods.clamp {
        return false;
    }
    let lod_const_zero = mods.lod && gather4_lod_is_const_zero(inst, shape, mods, a16, const_u32);
    if mods.lod && !lod_const_zero {
        return true;
    }
    if mods.offset {
        let const_word = if let Fields::Image { addr, .. } = &inst.fields {
            addr.first().and_then(|op| {
                if let Operand::Vector { reg, .. } = *op {
                    inst.read(Reg::V(reg))
                        .and_then(|v| const_u32.get(&v).copied())
                } else {
                    None
                }
            })
        } else {
            None
        };
        let in_range = const_word.is_some_and(|w| {
            let xyz = decode_const_image_offset(w);
            (-8..=7).contains(&xyz[0]) && (-8..=7).contains(&xyz[1])
        });
        return !in_range;
    }
    false
}

impl StageEmit<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_gather4_or_sampled_op(
        &self,
        writer: &mut Writer,
        op: MimgOp,
        unorm_shape: Option<ImageShape>,
        gather4_4tap: Option<(ImageShape, Option<u32>)>,
        ret_ty: u32,
        loaded_img: u32,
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
        let (nc, ndx, ndy) =
            self.normalize_unorm_coords(writer, unorm_shape, op, loaded_img, coord, ddx, ddy);
        if let (Some((shape, off_p)), MimgOp::Gather4(m)) = (gather4_4tap, op) {
            return self.emit_gather4_4tap(
                writer,
                shape,
                m,
                ret_ty,
                loaded_img,
                sampled_id,
                nc,
                gather_comp,
                lod,
                dref,
                off_p,
            );
        }
        self.emit_sampled_image_op(
            writer,
            op,
            ret_ty,
            sampled_id,
            nc,
            gather_comp,
            bias,
            lod,
            dref,
            ndx,
            ndy,
            min_lod,
            const_off,
        )
    }

    /// Lowers 2D/2DArray explicit-LOD or dynamic/out-of-range-offset `image_gather4*`
    /// via `OpImageQueryLevels` + `OpImageQuerySizeLod` + four texel-center
    /// `OpImageSampleExplicitLod` / `OpImageSampleDrefExplicitLod` taps.
    /// Expects `coord` already normalized (unnormalized `UNRM=1` inputs are divided
    /// by LOD-0 base dimensions by `normalize_unorm_coords`, matching `image_sample_l`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_gather4_4tap(
        &self,
        writer: &mut Writer,
        shape: ImageShape,
        mods: SampleModifiers,
        ret_ty: u32,
        loaded_img: u32,
        sampled_id: u32,
        coord: u32,
        gather_comp: i32,
        lod: Option<u32>,
        dref: Option<u32>,
        offset_word: Option<u32>,
    ) -> Result<u32, ShaderError> {
        const GLSL_FLOOR: u32 = 8;
        let f32_ty = self.f32_type;
        let u32_ty = self.u32_type;
        let i32_ty = self.i32_type.expect("i32 for gather4 4tap");
        let f_zero = self.constant(Ty::F32, 0, 0)?;
        let c_half = self.constant(Ty::F32, 0.5f32.to_bits(), 0)?;
        let c_1_5 = self.constant(Ty::F32, 1.5f32.to_bits(), 0)?;

        let op2 = |w: &mut Writer, opcode: u32, ty: u32, a: u32, b: u32| {
            let id = w.id();
            w.op(opcode, &[ty, id, a, b]);
            id
        };
        let glsl1 = |w: &mut Writer, ext: u32, ty: u32, a: u32| {
            let id = w.id();
            w.op(OP_EXT_INST, &[ty, id, self.glsl, ext, a]);
            id
        };
        let glsl2 = |w: &mut Writer, ext: u32, ty: u32, a: u32, b: u32| {
            let id = w.id();
            w.op(OP_EXT_INST, &[ty, id, self.glsl, ext, a, b]);
            id
        };
        let extract = |w: &mut Writer, ty: u32, composite: u32, idx: u32| {
            let id = w.id();
            w.op(OP_COMPOSITE_EXTRACT, &[ty, id, composite, idx]);
            id
        };

        let levels = writer.id();
        writer.op(OP_IMAGE_QUERY_LEVELS, &[u32_ty, levels, loaded_img]);
        let levels_ge1 = glsl2(writer, GLSL_U_MAX, u32_ty, levels, self.one);
        let max_mip = op2(writer, OP_I_SUB, u32_ty, levels_ge1, self.one);

        let lod_f = if mods.lod { lod.expect("lod") } else { f_zero };
        // NMax/NMin return the other operand for a NaN LOD (mip 0); FMax/FMin
        // leave it undefined, and it would then size the footprint.
        let lod_nonneg = glsl2(writer, GLSL_N_MAX, f32_ty, lod_f, f_zero);
        let max_mip_f = writer.id();
        writer.op(OP_CONVERT_U_TO_F, &[f32_ty, max_mip_f, max_mip]);
        let lod_bounded = glsl2(writer, GLSL_N_MIN, f32_ty, lod_nonneg, max_mip_f);
        let lod_round = glsl1(writer, GLSL_ROUND_EVEN, f32_ty, lod_bounded);
        let mip_u = writer.id();
        writer.op(OP_CONVERT_F_TO_U, &[u32_ty, mip_u, lod_round]);
        let mip = self.umin_u32(writer, mip_u, max_mip);
        let lod_clamped = writer.id();
        writer.op(OP_CONVERT_U_TO_F, &[f32_ty, lod_clamped, mip]);

        let size_ty = match shape {
            ImageShape::D2 => self.uvec2_type.expect("uvec2 for gather4 4tap"),
            ImageShape::D2Array => self.vec3_type,
            _ => unreachable!("gather4 4tap only supports D2 and D2Array"),
        };
        let c31 = self.constant(Ty::U32, 31, 0)?;
        let sz = writer.id();
        writer.op(
            OP_IMAGE_QUERY_SIZE_LOD,
            &[size_ty, sz, loaded_img, self.zero],
        );
        let wu_base = extract(writer, u32_ty, sz, 0);
        let hu_base = extract(writer, u32_ty, sz, 1);
        let wu = self.mip_spatial_extent(writer, wu_base, mip, c31);
        let hu = self.mip_spatial_extent(writer, hu_base, mip, c31);
        let w = writer.id();
        writer.op(OP_CONVERT_U_TO_F, &[f32_ty, w, wu]);
        let h = writer.id();
        writer.op(OP_CONVERT_U_TO_F, &[f32_ty, h, hu]);

        let u = extract(writer, f32_ty, coord, 0);
        let v = extract(writer, f32_ty, coord, 1);
        let layer = (shape == ImageShape::D2Array).then(|| extract(writer, f32_ty, coord, 2));

        let uw = op2(writer, OP_FMUL, f32_ty, u, w);
        let vh = op2(writer, OP_FMUL, f32_ty, v, h);
        let t_x = op2(writer, OP_FSUB, f32_ty, uw, c_half);
        let t_y = op2(writer, OP_FSUB, f32_ty, vh, c_half);
        let fl_x = glsl1(writer, GLSL_FLOOR, f32_ty, t_x);
        let fl_y = glsl1(writer, GLSL_FLOOR, f32_ty, t_y);

        let (b_x, b_y) = if let Some(off_word) = offset_word {
            let c_18 = self.constant(Ty::U32, 18, 0)?;
            let c_26 = self.constant(Ty::U32, 26, 0)?;
            let off_i32 = writer.id();
            writer.op(OP_BITCAST, &[i32_ty, off_i32, off_word]);
            let sx6_f = |wr: &mut Writer, shl_amt: u32| {
                let shl = op2(wr, OP_SHIFT_LEFT_LOGICAL, i32_ty, off_i32, shl_amt);
                let sra = op2(wr, OP_SHIFT_RIGHT_ARITHMETIC, i32_ty, shl, c_26);
                let f = wr.id();
                wr.op(OP_CONVERT_S_TO_F, &[f32_ty, f, sra]);
                f
            };
            let off_x_f = sx6_f(writer, c_26);
            let off_y_f = sx6_f(writer, c_18);
            (
                op2(writer, OP_FADD, f32_ty, fl_x, off_x_f),
                op2(writer, OP_FADD, f32_ty, fl_y, off_y_f),
            )
        } else {
            (fl_x, fl_y)
        };

        let bx05 = op2(writer, OP_FADD, f32_ty, b_x, c_half);
        let bx15 = op2(writer, OP_FADD, f32_ty, b_x, c_1_5);
        let by05 = op2(writer, OP_FADD, f32_ty, b_y, c_half);
        let by15 = op2(writer, OP_FADD, f32_ty, b_y, c_1_5);
        let u0 = op2(writer, OP_FDIV, f32_ty, bx05, w);
        let u1 = op2(writer, OP_FDIV, f32_ty, bx15, w);
        let v0 = op2(writer, OP_FDIV, f32_ty, by05, h);
        let v1 = op2(writer, OP_FDIV, f32_ty, by15, h);

        let coord_ty = match shape {
            ImageShape::D2 => self.v2float_type.expect("v2float for gather4 4tap"),
            ImageShape::D2Array => self.v3float_type.expect("v3float for gather4 4tap"),
            _ => unreachable!(),
        };
        let comp = u32::try_from(gather_comp).expect("gather4 comp");
        let elem_ty = if mods.compare || ret_ty == self.texel_type.unwrap_or(0) {
            f32_ty
        } else if ret_ty == self.ivec4_type.unwrap_or(0) {
            i32_ty
        } else {
            u32_ty
        };
        let tap_uvs = [(u0, v1), (u1, v1), (u1, v0), (u0, v0)];
        let mut taps = [0u32; 4];
        for (idx, (uk, vk)) in tap_uvs.into_iter().enumerate() {
            let ck = writer.id();
            if let Some(layer_id) = layer {
                writer.op(OP_COMPOSITE_CONSTRUCT, &[coord_ty, ck, uk, vk, layer_id]);
            } else {
                writer.op(OP_COMPOSITE_CONSTRUCT, &[coord_ty, ck, uk, vk]);
            }
            if mods.compare {
                let t = writer.id();
                writer.op(
                    OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD,
                    &[
                        f32_ty,
                        t,
                        sampled_id,
                        ck,
                        dref.expect("dref"),
                        IMAGE_OPERAND_LOD,
                        lod_clamped,
                    ],
                );
                taps[idx] = t;
            } else {
                let raw = writer.id();
                writer.op(
                    OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                    &[ret_ty, raw, sampled_id, ck, IMAGE_OPERAND_LOD, lod_clamped],
                );
                taps[idx] = extract(writer, elem_ty, raw, comp);
            }
        }
        let res = writer.id();
        writer.op(
            OP_COMPOSITE_CONSTRUCT,
            &[ret_ty, res, taps[0], taps[1], taps[2], taps[3]],
        );
        Ok(res)
    }
}
