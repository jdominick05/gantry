//! The image instruction arms: `image_load*`, `image_store*`, `image_sample*`,
//! `image_gather4*`, `image_get_lod`, `image_get_resinfo`, and `image_atomic_*`
//! through RFC 0005's fixed texture set.
use super::*;

struct CubeCoords {
    dir: u32,
    slice: u32,
    ddx: Option<u32>,
    ddy: Option<u32>,
}

#[derive(Clone, Copy)]
struct RsrcFormatFlags {
    is_r32ui: u32,
    is_uint_unknown: u32,
    is_stencil: u32,
    is_sint: u32,
    is_any_uint: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StorageReadKind {
    Float,
    R32Uint,
    UintUnknown,
    Sint,
}

const OP_CONVERT_F_TO_U: u32 = 109;
const OP_CONVERT_S_TO_F: u32 = 111;
const OP_CONVERT_U_TO_F: u32 = 112;
const OP_FDIV: u32 = 136;
const GLSL_ROUND_EVEN: u32 = 2;
const GLSL_F_MIN: u32 = 37;
const GLSL_F_MAX: u32 = 40;
const GLSL_U_MAX: u32 = 41;

/// Returns whether a `image_gather4_l` / `_c_l` / `_l_o` / `_c_l_o` instruction's
/// explicit `lod` VGPR operand is provably constant `+0.0` or `-0.0`, making
/// core SPIR-V `OpImageGather` / `OpImageDrefGather` (mip 0) exact.
pub(super) fn gather4_lod_is_const_zero(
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
pub(super) fn decode_const_image_offset(word: u32) -> [i32; 3] {
    let sx6 = |shift: u32| -> i32 {
        let raw = ((word >> shift) & 0x3F) as i32;
        (raw << 26) >> 26
    };
    [sx6(0), sx6(8), sx6(16)]
}

/// Returns whether a 2D or 2DArray `image_gather4*` site needs the portable
/// 4-tap explicit-LOD lowering instead of core `OpImageGather` / `OpImageDrefGather`.
pub(super) fn gather4_needs_4tap(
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
    pub(super) fn mimg_inst(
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

    fn read_sgpr_u32(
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
    fn static_sampler_words(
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

    fn read_vgpr(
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

    fn unpack_u32_list(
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

    fn unpack_f16_list(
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

    fn ult_u32(&self, writer: &mut Writer, a: u32, b: u32) -> u32 {
        let id = writer.id();
        writer.op(OP_U_LESS_THAN, &[self.bool_type, id, a, b]);
        id
    }

    fn is_cube_array_rsrc(
        &self,
        writer: &mut Writer,
        defined: &std::collections::HashSet<Value>,
        inst: &Inst,
        rsrc: u8,
        offset: usize,
    ) -> Result<u32, ShaderError> {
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
    /// One integer image coordinate. The IR's dwords are untyped, so a value
    /// the type table saw as f32 is reinterpreted rather than converted: a
    /// coordinate register is a bit pattern the ISA reads as an integer.
    fn image_coordinate(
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
    fn image_texel_coords(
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

    fn construct_coord(&self, writer: &mut Writer, coord_type: u32, comps: &[u32]) -> u32 {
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

    fn umin_u32(&self, writer: &mut Writer, a: u32, b: u32) -> u32 {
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
    fn mip_spatial_extent(&self, writer: &mut Writer, base_dim: u32, mip: u32, c31: u32) -> u32 {
        let shift = self.umin_u32(writer, mip, c31);
        let shifted = writer.id();
        writer.op(
            OP_SHIFT_RIGHT_LOGICAL,
            &[self.u32_type, shifted, base_dim, shift],
        );
        self.umax_u32(writer, shifted, self.one)
    }

    fn uge_u32(&self, writer: &mut Writer, a: u32, b: u32) -> u32 {
        let id = writer.id();
        writer.op(OP_U_GREATER_THAN_EQUAL, &[self.bool_type, id, a, b]);
        id
    }

    /// One normalized float image coordinate for `image_sample`. The IR's
    /// dwords are untyped, so a value the type table saw as u32 is
    /// reinterpreted rather than converted: a coordinate register is a float
    /// bit pattern the ISA reads as a normalized float.
    fn image_float_coordinate(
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

    fn decode_rsrc_format(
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

    fn swizzle_stencil_uvec4(&self, writer: &mut Writer, is_stencil: u32, fetched: u32) -> u32 {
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
    fn write_image_channels(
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

    fn pack_d16_writes(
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

    fn write_d16_uvec4_channels(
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
    fn masked_image_refused(&self, site: (usize, usize), inst: &Inst, allowed: bool) -> bool {
        if !self.uses_exec || !memory_guard_needed(self.program, inst) {
            return false;
        }
        let Fields::Image { rsrc, sampler, .. } = &inst.fields else {
            return true;
        };
        let uniform = |operand: &Operand, is_sampler: bool| match *operand {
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
        };
        !(allowed && uniform(rsrc, false) && sampler.as_ref().is_none_or(|s| uniform(s, true)))
    }

    pub(super) fn image_load(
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
        check_image_common_flags(*dmask, true, *r128, *d16, true, *tfe, *lwe, offset)?;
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
            code: rsrc,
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

        // T# words 0-2 (and 4 for 3D / arrays): the slot, then the packed
        // extent fields. The shader reads no other field; the runtime validates them.
        let word = |index: u8| -> Result<u32, ShaderError> {
            let code = rsrc.checked_add(index).ok_or(ShaderError::Unsupported {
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

        let coordinates = self.construct_coord(writer, coord_type, &clamped_coords);
        let texel = writer.id();
        writer.op(
            OP_FUNCTION_CALL,
            &[u4, texel, helper.function, slot, word1, coordinates],
        );
        let result = writer.id();
        writer.op(OP_SELECT, &[u4, result, inside, texel, u4_zero]);
        if *d16 {
            self.write_d16_uvec4_channels(writer, defined, inst, result, word1, *dmask, offset)
        } else {
            self.write_image_channels(writer, defined, inst, result, *dmask, offset, true)
        }
    }

    pub(super) fn image_sample_family(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        site: (usize, usize),
        op: MimgOp,
    ) -> Result<(), ShaderError> {
        let offset = inst.machine.offset;
        let name = inst.name();
        let Fields::Image {
            addr,
            rsrc,
            sampler,
            dmask,
            dim,
            unorm,
            r128,
            a16,
            d16,
            tfe,
            lwe,
            ..
        } = &inst.fields
        else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        let is_cube = u32::from(*dim) == IMAGE_DIM_CUBE;
        let shape = if is_cube {
            ImageShape::Cube
        } else {
            let Some(shape) = ImageShape::from_mimg_dim(*dim) else {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: image_dim_refusal(*dim),
                });
            };
            shape
        };

        let is_gather = matches!(op, MimgOp::Gather4(_));
        let is_get_lod = matches!(op, MimgOp::GetLod);
        if is_gather && !is_cube && !matches!(shape, ImageShape::D2 | ImageShape::D2Array) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image_gather4 dimension",
            });
        }
        if matches!(op, MimgOp::Sample(m) if m.compare) && shape == ImageShape::D3 {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image_sample_c 3d",
            });
        }
        if is_gather {
            let compare = matches!(op, MimgOp::Gather4(m) if m.compare);
            let valid_dmask = if compare {
                *dmask == 0x1
            } else {
                (*dmask & 0xF) == *dmask && dmask.count_ones() == 1
            };
            if !valid_dmask {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "image dmask",
                });
            }
            check_image_common_flags(0xF, true, *r128, *d16, true, *tfe, *lwe, offset)?;
            let want_writes = if *d16 { 2 } else { 4 };
            if inst.writes.len() != want_writes {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "image write count",
                });
            }
        } else {
            check_image_common_flags(*dmask, true, *r128, *d16, !is_get_lod, *tfe, *lwe, offset)?;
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
        }
        if is_cube && *unorm {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image unorm",
            });
        }
        let mods = match op {
            MimgOp::Sample(m) | MimgOp::Gather4(m) => m,
            _ => SampleModifiers::default(),
        };
        let gather4_4tap = if let MimgOp::Gather4(m) = op {
            // SPIR-V OpImageGather / OpImageDrefGather in Vulkan 1.3 always operate
            // on mip level 0 and cannot carry Bias, MinLod, non-zero/dynamic Lod,
            // dynamic/out-of-range offsets, or Fragment implicit LOD.
            // Provably constant 0.0 / -0.0 `_l` with absent/in-range offset uses core
            // gather; 2D and 2DArray explicit non-zero/dynamic `_l` or dynamic/OOB `_o`
            // lower via 4-tap `OpImageSampleExplicitLod`.
            let lod_const_zero = m.lod
                && !m.bias
                && !m.clamp
                && gather4_lod_is_const_zero(inst, shape, m, *a16, self.const_u32);
            let needs_4tap = !is_cube && gather4_needs_4tap(inst, shape, m, *a16, self.const_u32);
            if m.bias || m.clamp || (m.lod && !lod_const_zero && !needs_4tap) {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "image_gather4 lod modifier",
                });
            }
            if self.stage == Stage::Fragment && !m.lod && !m.lod_zero {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "image_gather4 implicit lod",
                });
            }
            needs_4tap
        } else {
            false
        };
        if is_cube && mods.offset {
            return Err(ShaderError::Unsupported {
                offset,
                what: "cube image offset",
            });
        }
        let requires_fragment = is_get_lod
            || matches!(
                op,
                MimgOp::Sample(m) if m.bias || (m.clamp && !m.grad)
            );
        if requires_fragment && self.stage != Stage::Fragment {
            return Err(ShaderError::Unsupported {
                offset,
                what: "non-fragment implicit lod",
            });
        }
        let wqm_exact = self.stage == Stage::Fragment
            && inst
                .read(Reg::S(crate::ir::EXEC))
                .is_some_and(|v| self.wqm.exact.contains(&v));
        // RFC 0013 section 11.4: an explicit-LOD sample, a non-Fragment
        // `image_sample` / `_c` / `_o` / `_c_o` (which `emit_sampled_image_op`
        // lowers to `OpImageSampleExplicitLod(..., Lod, 0.0)` with zero
        // derivatives), or zero-derivative `image_gather4*` (lines 960-980
        // enforce mip 0 with no derivatives) with wave-uniform descriptors is
        // safe under a narrowed EXEC (no derivative needs the other lanes). An
        // implicit-LOD form in Fragment (`image_sample` without `_l`/`_lz`/`_d`,
        // and `image_get_lod`) is safe under a narrowed, non-exact EXEC under
        // RFC 0007 section 6.6's recorded assumption — the texture unit reads
        // every quad lane's current coordinates for the derivatives, and the
        // translator keeps them — provided the descriptors are wave-uniform
        // and every coordinate value is helper-exact (the section 6.5 rule), so
        // a helper lane's coordinate is the console's. The sample then executes
        // for every invocation and `write_image_channels`' EXEC select keeps
        // the result only where EXEC is set. Outside exact WQM and that proof
        // it stays refused by name.
        let implicit_lod_form =
            matches!(op, MimgOp::GetLod) || matches!(op, MimgOp::Sample(m) if m.is_implicit_lod());
        let use_implicit = implicit_lod_form && self.stage == Stage::Fragment;
        let explicit_lod = !use_implicit;
        // #386 closure under EFEM (#466, #469):
        // - Entry-`EXEC` (`!uses_exec` or `exec == entry_exec`, where
        //   `!memory_guard_needed`) and exact-WQM (`wqm_exact == true`) match
        //   hardware under EFEM (`entry_exec = !HelperInvocation` keeps
        //   pre-WQM helper writes as `OpUndef` matching hardware, and
        //   straight-line `!uses_exec` `v_interp` uses Vulkan's implicit quad
        //   derivatives).
        // - Narrowed/masked implicit-LOD samples (`masked_implicit`) enforce
        //   `HalfFaithful` coordinates below (`masked image sample helper lane`).
        let masked_implicit = implicit_lod_form
            && self.stage == Stage::Fragment
            && !wqm_exact
            && self.uses_exec
            && memory_guard_needed(self.program, inst);
        let approx_helper = self.helper_lane_policy == HelperLanePolicy::Approximate;
        if !approx_helper && masked_implicit && self.masked_image_refused(site, inst, true) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "masked image sample",
            });
        }
        if !approx_helper
            && self.masked_image_refused(site, inst, explicit_lod)
            && !wqm_exact
            && !masked_implicit
        {
            return Err(ShaderError::Unsupported {
                offset,
                what: "masked image sample",
            });
        }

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
        let Some(Operand::Scalar {
            code: srsrc,
            dwords: 4,
        }) = sampler
        else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "sampler descriptor",
            });
        };

        let mimg_coords = shape.mimg_coords();
        let mimg_grads = if mods.grad {
            shape.mimg_grad_components()
        } else {
            0
        };
        let grad_dwords_per_axis = if *a16 {
            mimg_grads.div_ceil(2)
        } else {
            mimg_grads
        };
        let packed_count = mimg_coords + u8::from(mods.lod || mods.clamp);
        let packed_dwords = if *a16 {
            packed_count.div_ceil(2)
        } else {
            packed_count
        };
        let expected_dwords = u8::from(mods.offset)
            + u8::from(mods.bias)
            + u8::from(mods.compare)
            + 2 * grad_dwords_per_axis
            + packed_dwords;
        let regs = flatten_image_addr(addr, expected_dwords, offset)?;

        let mut idx = 0usize;
        let offset_reg = if mods.offset {
            let r = regs[idx];
            idx += 1;
            Some(r)
        } else {
            None
        };
        let bias_id = if mods.bias {
            let r = regs[idx];
            idx += 1;
            Some(self.image_float_coordinate(writer, defined, inst, r, offset)?)
        } else {
            None
        };
        let dref_id = if mods.compare {
            let r = regs[idx];
            idx += 1;
            Some(self.image_float_coordinate(writer, defined, inst, r, offset)?)
        } else {
            None
        };
        let (ddx_regs, ddy_regs) = if mods.grad {
            let n = usize::from(grad_dwords_per_axis);
            let dx = &regs[idx..idx + n];
            let dy = &regs[idx + n..idx + 2 * n];
            idx += 2 * n;
            (Some(dx), Some(dy))
        } else {
            (None, None)
        };
        let packed_regs = &regs[idx..idx + usize::from(packed_dwords)];
        let coord_vgpr_count = usize::from(if *a16 {
            mimg_coords.div_ceil(2)
        } else {
            mimg_coords
        });
        let coord_regs = &packed_regs[..coord_vgpr_count];
        // RFC 0007 section 6.6: under the recorded assumption the inactive
        // lanes' coordinates feed the derivatives, so every coordinate
        // value must satisfy its required `HalfFaithful` bits (`LO` for packed
        // 1D / last odd dword under `a16` when no `lod`/`clamp` shares `HI`,
        // `FULL` otherwise) globally or on an enclosing faithful quad-uniform
        // mask `Q` (`EXEC == Q` or `EXEC <= Q`, including bracketed `HelperOff`).
        if masked_implicit && self.helper_lane_policy == HelperLanePolicy::Strict {
            let exec_val = inst.read(Reg::S(crate::ir::EXEC));
            let quad_scope = exec_val.and_then(|ev| {
                self.wqm
                    .enclosing_quad_uniform(ev, &self.helper_faithful.masks)
            });
            let coords_on = |q: Option<Value>| {
                coord_regs.iter().enumerate().all(|(i, &reg)| {
                    let need = coord_half_need(*a16, mimg_coords, mods.lod || mods.clamp, i);
                    inst.read(Reg::V(reg)).is_some_and(|v| {
                        self.helper_faithful.has_at(v, need, site.0)
                            || q.is_some_and(|qm| {
                                self.helper_faithful
                                    .is_faithful_on_at(v, need, qm, &self.wqm, site.0)
                            })
                    })
                })
            };
            let coords_faithful = coords_on(quad_scope)
                || exec_val.is_some_and(|ev| {
                    self.wqm.quad_uniform.iter().any(|&q| {
                        self.helper_faithful.is_mask(q)
                            && (!self.program.wave64
                                || self
                                    .wqm
                                    .pair_hi
                                    .get(&q)
                                    .is_some_and(|hi| self.helper_faithful.is_mask(*hi)))
                            && self.helper_faithful.mask_sub_of(ev, q, &self.wqm)
                            && coords_on(Some(q))
                    })
                });
            if !coords_faithful {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "masked image sample helper lane",
                });
            }
        }
        let (a16_coords, a16_ddx, a16_ddy, lod_or_clamp_id) = if *a16 {
            let mut ddx = ddx_regs
                .map(|r| self.unpack_f16_list(writer, defined, inst, r, mimg_grads, offset))
                .transpose()?;
            let mut ddy = ddy_regs
                .map(|r| self.unpack_f16_list(writer, defined, inst, r, mimg_grads, offset))
                .transpose()?;
            let mut packed =
                self.unpack_f16_list(writer, defined, inst, packed_regs, packed_count, offset)?;
            let lod_clamp = (mods.lod || mods.clamp).then(|| packed.pop().expect("lod/clamp"));
            (Some(packed), ddx.take(), ddy.take(), lod_clamp)
        } else {
            let lod_clamp = if mods.lod || mods.clamp {
                let r = packed_regs[usize::from(mimg_coords)];
                Some(self.image_float_coordinate(writer, defined, inst, r, offset)?)
            } else {
                None
            };
            (None, None, None, lod_clamp)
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
        // #372 / #482: a static sampler's S# is loaded from the table entry,
        // not materialized in SGPRs.
        let (sampler_slot, sampler_word1) = match self
            .static_sampler_sites
            .get(&site)
            .or_else(|| self.static_sampler_groups.get(srsrc))
        {
            Some(&(member_index, index)) => {
                self.static_sampler_words(writer, member_index, index, offset)?
            }
            None => {
                let s_slot = self.read_sgpr_u32(
                    defined,
                    inst,
                    *srsrc,
                    "sampler descriptor",
                    "sampler descriptor is not defined",
                    offset,
                )?;
                let scode1 = srsrc.checked_add(1).ok_or(ShaderError::Unsupported {
                    offset,
                    what: "sampler descriptor",
                })?;
                let s_word1 = self.read_sgpr_u32(
                    defined,
                    inst,
                    scode1,
                    "sampler descriptor",
                    "sampler descriptor is not defined",
                    offset,
                )?;
                (s_slot, s_word1)
            }
        };

        let sample_ret_ty = |op: MimgOp| -> u32 {
            match op {
                MimgOp::GetLod => self.v2float_type.expect("v2float for get_lod"),
                MimgOp::Sample(m) if m.compare => self.f32_type,
                MimgOp::Gather4(m) if m.compare => {
                    self.texel_type.expect("v4float for compare gather")
                }
                _ => self.uvec4_type.expect("uvec4 for sample"),
            }
        };

        if is_cube {
            let Some(cube_key) = self.cube_sample_sites.get(&site) else {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "image set",
                });
            };
            let Some(&cube_site) = self.cube_samples.get(cube_key) else {
                return Err(ShaderError::Unsupported {
                    offset,
                    what: "image set",
                });
            };
            let is_array = self.is_cube_array_rsrc(writer, defined, inst, *rsrc, offset)?;
            let mut s_t_face = [0u32; 3];
            if let Some(coords) = &a16_coords {
                s_t_face.copy_from_slice(&coords[..3]);
            } else {
                for (i, &reg) in coord_regs.iter().enumerate() {
                    s_t_face[i] =
                        self.image_float_coordinate(writer, defined, inst, reg, offset)?;
                }
            }
            let ddx_st = if let Some(dx) = a16_ddx {
                Some([dx[0], dx[1]])
            } else {
                ddx_regs
                    .map(|r| {
                        Ok::<[u32; 2], ShaderError>([
                            self.image_float_coordinate(writer, defined, inst, r[0], offset)?,
                            self.image_float_coordinate(writer, defined, inst, r[1], offset)?,
                        ])
                    })
                    .transpose()?
            };
            let ddy_st = if let Some(dy) = a16_ddy {
                Some([dy[0], dy[1]])
            } else {
                ddy_regs
                    .map(|r| {
                        Ok::<[u32; 2], ShaderError>([
                            self.image_float_coordinate(writer, defined, inst, r[0], offset)?,
                            self.image_float_coordinate(writer, defined, inst, r[1], offset)?,
                        ])
                    })
                    .transpose()?
            };
            let cube = self.build_cube_coords(writer, s_t_face, ddx_st, ddy_st, offset)?;

            let ret_ty = sample_ret_ty(op);
            let mut call_args = vec![
                ret_ty,
                0,
                cube_site.function,
                slot,
                word1,
                sampler_slot,
                sampler_word1,
                cube.dir,
            ];
            if !is_get_lod {
                call_args.push(cube.slice);
            }
            call_args.push(is_array);
            match op {
                MimgOp::Sample(m) => {
                    if m.bias {
                        call_args.push(bias_id.expect("bias"));
                    }
                    if m.lod {
                        call_args.push(lod_or_clamp_id.expect("lod"));
                    }
                    if m.compare {
                        call_args.push(dref_id.expect("dref"));
                    }
                    if m.grad {
                        call_args.push(cube.ddx.expect("ddx"));
                        call_args.push(cube.ddy.expect("ddy"));
                    }
                    if m.clamp {
                        call_args.push(lod_or_clamp_id.expect("min_lod"));
                    }
                }
                MimgOp::Gather4(m) => {
                    if m.compare {
                        call_args.push(dref_id.expect("dref"));
                    }
                }
                _ => {}
            }
            let raw = writer.id();
            call_args[1] = raw;
            writer.op(OP_FUNCTION_CALL, &call_args);
            return self.write_mimg_sample_result(
                writer, defined, inst, op, raw, word1, *dmask, *d16, offset,
            );
        }

        // Non-cube image shapes: D1, D1Array, D2, D2Array, D3.
        let Some(sample_key) = self.image_sample_sites.get(&site) else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image set",
            });
        };
        let Some(sample) = self.image_samples.get(sample_key).copied() else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image set",
            });
        };
        let Some(samplers) = self.samplers else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "sampler set",
            });
        };
        if self.texel_type.is_none() {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image set",
            });
        }
        let Some((_, coord_type)) = samplers.sampled[shape.index()] else {
            return Err(ShaderError::Unsupported {
                offset,
                what: "sampler set",
            });
        };

        // Resolve static constant ConstOffset (within Vulkan -8..=7) for
        // `image_sample*` and fast-path `image_gather4*`; 4-tap `image_gather4*`
        // passes the raw packed offset word so dynamic and out-of-range offsets work.
        let gather4_offset_id = if gather4_4tap {
            offset_reg
                .map(|r| self.image_coordinate(writer, defined, inst, r, offset))
                .transpose()?
        } else {
            if offset_reg.is_some() {
                let off_comps = shape.offset_components();
                if let Some(&xyz) = self.const_offsets.get(&site) {
                    if xyz[..usize::from(off_comps)]
                        .iter()
                        .any(|&c| !(-8..=7).contains(&c))
                    {
                        return Err(ShaderError::Unsupported {
                            offset,
                            what: if is_gather {
                                "image_gather4 offset out of range"
                            } else {
                                "image_sample offset out of range"
                            },
                        });
                    }
                } else {
                    return Err(ShaderError::Unsupported {
                        offset,
                        what: if is_gather {
                            "image_gather4 dynamic offset"
                        } else {
                            "dynamic sample offset"
                        },
                    });
                }
            }
            None
        };

        let coord_comps = if let Some(coords) = a16_coords {
            coords
        } else {
            let mut comps = Vec::with_capacity(coord_regs.len());
            for &reg in coord_regs {
                comps.push(self.image_float_coordinate(writer, defined, inst, reg, offset)?);
            }
            comps
        };
        let coordinates = if is_get_lod {
            let n = usize::from(shape.query_lod_components());
            let q_ty = match n {
                1 => self.f32_type,
                2 => self.v2float_type.expect("v2float for query_lod"),
                _ => self.v3float_type.expect("v3float for query_lod"),
            };
            self.construct_coord(writer, q_ty, &coord_comps[..n])
        } else {
            self.construct_coord(writer, coord_type, &coord_comps)
        };

        let (ddx_id, ddy_id) = if let (Some(dx_r), Some(dy_r)) = (ddx_regs, ddy_regs) {
            let g_ty = match shape.grad_components() {
                1 => self.f32_type,
                2 => self.v2float_type.expect("v2float grad"),
                _ => self.v3float_type.expect("v3float grad"),
            };
            let dx_c = if let Some(dx) = a16_ddx {
                dx
            } else {
                let mut c = Vec::with_capacity(dx_r.len());
                for &r in dx_r {
                    c.push(self.image_float_coordinate(writer, defined, inst, r, offset)?);
                }
                c
            };
            let dy_c = if let Some(dy) = a16_ddy {
                dy
            } else {
                let mut c = Vec::with_capacity(dy_r.len());
                for &r in dy_r {
                    c.push(self.image_float_coordinate(writer, defined, inst, r, offset)?);
                }
                c
            };
            (
                Some(self.construct_coord(writer, g_ty, &dx_c)),
                Some(self.construct_coord(writer, g_ty, &dy_c)),
            )
        } else {
            (None, None)
        };

        let ret_ty = sample_ret_ty(op);
        let mut call_args = vec![
            ret_ty,
            0,
            sample.function,
            slot,
            word1,
            sampler_slot,
            sampler_word1,
            coordinates,
        ];
        match op {
            MimgOp::Sample(m) => {
                if m.bias {
                    call_args.push(bias_id.expect("bias"));
                }
                if m.lod {
                    call_args.push(lod_or_clamp_id.expect("lod"));
                }
                if m.compare {
                    call_args.push(dref_id.expect("dref"));
                }
                if m.grad {
                    call_args.push(ddx_id.expect("ddx"));
                    call_args.push(ddy_id.expect("ddy"));
                }
                if m.clamp {
                    call_args.push(lod_or_clamp_id.expect("min_lod"));
                }
            }
            MimgOp::Gather4(m) => {
                if m.compare {
                    call_args.push(dref_id.expect("dref"));
                }
                if gather4_4tap {
                    if m.lod {
                        call_args.push(lod_or_clamp_id.expect("lod"));
                    }
                    if m.offset {
                        call_args.push(gather4_offset_id.expect("gather4 offset"));
                    }
                }
            }
            _ => {}
        }
        let raw = writer.id();
        call_args[1] = raw;
        writer.op(OP_FUNCTION_CALL, &call_args);
        self.write_mimg_sample_result(writer, defined, inst, op, raw, word1, *dmask, *d16, offset)
    }

    #[allow(clippy::too_many_arguments)]
    fn write_mimg_sample_result(
        &self,
        writer: &mut Writer,
        defined: &mut std::collections::HashSet<Value>,
        inst: &Inst,
        op: MimgOp,
        raw: u32,
        word1: u32,
        dmask: u8,
        d16: bool,
        offset: usize,
    ) -> Result<(), ShaderError> {
        match op {
            MimgOp::Gather4(m) => {
                if d16 {
                    if m.compare {
                        let mut narrowed = Vec::with_capacity(4);
                        for ch in 0..4u32 {
                            let comp = writer.id();
                            writer.op(OP_COMPOSITE_EXTRACT, &[self.f32_type, comp, raw, ch]);
                            narrowed.push(self.f32_to_f16_bits(writer, comp, false, offset)?);
                        }
                        self.pack_d16_writes(writer, defined, inst, &narrowed, offset)
                    } else {
                        self.write_d16_uvec4_channels(
                            writer, defined, inst, raw, word1, 0xF, offset,
                        )
                    }
                } else {
                    self.write_image_channels(writer, defined, inst, raw, 0xF, offset, !m.compare)
                }
            }
            MimgOp::Sample(m) if m.compare => {
                if d16 {
                    let f16_val = self.f32_to_f16_bits(writer, raw, false, offset)?;
                    let count = dmask.count_ones() as usize;
                    let narrowed: Vec<u32> = (0..count)
                        .map(|i| if i == 0 { f16_val } else { self.zero })
                        .collect();
                    self.pack_d16_writes(writer, defined, inst, &narrowed, offset)
                } else {
                    // Scalar depth comparison returns f32 in the lowest active dmask channel;
                    // any additional active channels receive 0.0.
                    let fzero = self.constant(Ty::F32, 0, offset)?;
                    for (idx, &(_, value)) in inst.writes.iter().enumerate() {
                        let src = if idx == 0 { raw } else { fzero };
                        let dst = self.slot(value, offset)?;
                        let target = if self.uses_exec { writer.id() } else { dst };
                        writer.op(OP_BITCAST, &[self.u32_type, target, src]);
                        self.finish_vector_pc_safe(writer, defined, inst, value, target, Ty::U32)?;
                    }
                    Ok(())
                }
            }
            MimgOp::GetLod => {
                let fzero = self.constant(Ty::F32, 0, offset)?;
                let channels = (0..4u32).filter(|&ch| (dmask >> ch) & 1 != 0);
                for (channel, &(_, value)) in channels.zip(inst.writes.iter()) {
                    let src = if channel < 2 {
                        let ex = writer.id();
                        writer.op(OP_COMPOSITE_EXTRACT, &[self.f32_type, ex, raw, channel]);
                        ex
                    } else {
                        fzero
                    };
                    let dst = self.slot(value, offset)?;
                    let target = if self.uses_exec { writer.id() } else { dst };
                    writer.op(OP_BITCAST, &[self.u32_type, target, src]);
                    self.finish_vector_pc_safe(writer, defined, inst, value, target, Ty::U32)?;
                }
                Ok(())
            }
            _ => {
                if d16 {
                    self.write_d16_uvec4_channels(writer, defined, inst, raw, word1, dmask, offset)
                } else {
                    self.write_image_channels(writer, defined, inst, raw, dmask, offset, true)
                }
            }
        }
    }

    fn build_cube_coords(
        &self,
        writer: &mut Writer,
        s_t_face: [u32; 3],
        ddx_st: Option<[u32; 2]>,
        ddy_st: Option<[u32; 2]>,
        offset: usize,
    ) -> Result<CubeCoords, ShaderError> {
        const OP_FNEGATE: u32 = 127;
        const GLSL_FLOOR: u32 = 8;
        let f = |v: f32| self.constant(Ty::F32, v.to_bits(), offset);
        let c1_5 = f(1.5)?;
        let c2 = f(2.0)?;
        let c8 = f(8.0)?;
        let cpos1 = f(1.0)?;
        let cneg1 = f(-1.0)?;
        let c0 = f(0.0)?;
        let f_faces = [f(0.0)?, f(1.0)?, f(2.0)?, f(3.0)?, f(4.0)?];

        let fsub = |writer: &mut Writer, a: u32, b: u32| {
            let id = writer.id();
            writer.op(OP_FSUB, &[self.f32_type, id, a, b]);
            id
        };
        let fmul = |writer: &mut Writer, a: u32, b: u32| {
            let id = writer.id();
            writer.op(OP_FMUL, &[self.f32_type, id, a, b]);
            id
        };
        let fdiv = |writer: &mut Writer, a: u32, b: u32| {
            let id = writer.id();
            writer.op(OP_FDIV, &[self.f32_type, id, a, b]);
            id
        };
        let fneg = |writer: &mut Writer, a: u32| {
            let id = writer.id();
            writer.op(OP_FNEGATE, &[self.f32_type, id, a]);
            id
        };
        let sel = |writer: &mut Writer, c: u32, t: u32, fls: u32| {
            let id = writer.id();
            writer.op(OP_SELECT, &[self.f32_type, id, c, t, fls]);
            id
        };

        let s_m = fsub(writer, s_t_face[0], c1_5);
        let t_m = fsub(writer, s_t_face[1], c1_5);
        let u = fmul(writer, c2, s_m);
        let v = fmul(writer, c2, t_m);

        let face_floor = writer.id();
        writer.op(
            OP_EXT_INST,
            &[
                self.f32_type,
                face_floor,
                self.glsl,
                GLSL_FLOOR,
                s_t_face[2],
            ],
        );
        // Per RDNA2 ISA, cube-array packed face_id = slice * 8 + face (slots 6..=7 unused).
        let slice_div = fdiv(writer, face_floor, c8);
        let slice = writer.id();
        writer.op(
            OP_EXT_INST,
            &[self.f32_type, slice, self.glsl, GLSL_FLOOR, slice_div],
        );
        let slice_8 = fmul(writer, slice, c8);
        let face = fsub(writer, face_floor, slice_8);

        let mut is_face = [0u32; 5];
        for (i, &fc) in f_faces.iter().enumerate() {
            let cmp = writer.id();
            writer.op(OP_F_ORD_EQUAL, &[self.bool_type, cmp, face, fc]);
            is_face[i] = cmp;
        }
        let is_2_or_3 = writer.id();
        writer.op(
            OP_LOGICAL_OR,
            &[self.bool_type, is_2_or_3, is_face[2], is_face[3]],
        );
        let is_pos_u_x = writer.id();
        writer.op(
            OP_LOGICAL_OR,
            &[self.bool_type, is_pos_u_x, is_2_or_3, is_face[4]],
        );

        let v3 = self.v3float_type.expect("v3float for cube");
        let map_vec3 = |writer: &mut Writer, u: u32, v: u32, pos: u32, neg: u32| {
            let nu = fneg(writer, u);
            let nv = fneg(writer, v);
            let rx_other = sel(writer, is_pos_u_x, u, nu);
            let rx_1 = sel(writer, is_face[1], neg, rx_other);
            let rx = sel(writer, is_face[0], pos, rx_1);

            let ry_3 = sel(writer, is_face[3], neg, nv);
            let ry = sel(writer, is_face[2], pos, ry_3);

            let rz_3 = sel(writer, is_face[3], nv, neg);
            let rz_2 = sel(writer, is_face[2], v, rz_3);
            let rz_1 = sel(writer, is_face[1], u, rz_2);
            let rz_0 = sel(writer, is_face[0], nu, rz_1);
            let rz = sel(writer, is_face[4], pos, rz_0);

            self.construct_coord(writer, v3, &[rx, ry, rz])
        };

        let dir = map_vec3(writer, u, v, cpos1, cneg1);
        let ddx = ddx_st.map(|[ds, dt]| {
            let du = fmul(writer, c2, ds);
            let dv = fmul(writer, c2, dt);
            map_vec3(writer, du, dv, c0, c0)
        });
        let ddy = ddy_st.map(|[ds, dt]| {
            let du = fmul(writer, c2, ds);
            let dv = fmul(writer, c2, dt);
            map_vec3(writer, du, dv, c0, c0)
        });
        Ok(CubeCoords {
            dir,
            slice,
            ddx,
            ddy,
        })
    }

    /// Guard a binding-0 helper function against a null image slot 0 (the
    /// helper returns zero without indexing the array). A sampler slot 0 is
    /// not guarded: RFC 0013 section 7.3 makes a zero S# the point/clamp
    /// sampler the host writes at slot 0 of binding 1, so a sample through it
    /// is the sample that sampler gives (`sampler_param` stays for a caller
    /// that wants the old guard).
    fn emit_null_guard_fn<N, V>(
        &self,
        writer: &mut Writer,
        ret_ty: u32,
        slot_param: u32,
        sampler_param: Option<u32>,
        emit_null: N,
        emit_valid: V,
    ) -> Result<(), ShaderError>
    where
        N: FnOnce(&Self, &mut Writer) -> Result<u32, ShaderError>,
        V: FnOnce(&Self, &mut Writer, u32) -> Result<(u32, u32), ShaderError>,
    {
        let entry = writer.id();
        writer.op(OP_LABEL, &[entry]);
        let slot_ok = writer.id();
        writer.op(
            OP_I_NOT_EQUAL,
            &[self.bool_type, slot_ok, slot_param, self.zero],
        );
        let cond = match sampler_param {
            Some(sp) => {
                let smp_ok = writer.id();
                writer.op(OP_I_NOT_EQUAL, &[self.bool_type, smp_ok, sp, self.zero]);
                self.logical_and(writer, slot_ok, smp_ok)
            }
            None => slot_ok,
        };
        let valid_bb = writer.id();
        let null_bb = writer.id();
        let top_merge = writer.id();
        writer.op(OP_SELECTION_MERGE, &[top_merge, 0]);
        writer.op(OP_BRANCH_CONDITIONAL, &[cond, valid_bb, null_bb]);

        writer.op(OP_LABEL, &[null_bb]);
        let null_val = emit_null(self, writer)?;
        writer.op(OP_BRANCH, &[top_merge]);

        writer.op(OP_LABEL, &[valid_bb]);
        let (valid_val, valid_end_bb) = emit_valid(self, writer, valid_bb)?;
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

    fn emit_zero_float_ret(&self, writer: &mut Writer, ret_ty: u32) -> Result<u32, ShaderError> {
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

    fn emit_zero_ret(&self, writer: &mut Writer, ret_ty: u32) -> Result<u32, ShaderError> {
        if Some(ret_ty) == self.uvec4_type {
            return Ok(self.uvec4_zero.expect("uvec4_zero"));
        }
        self.emit_zero_float_ret(writer, ret_ty)
    }

    #[allow(clippy::too_many_arguments)]
    fn normalize_unorm_coords(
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
    fn emit_typed_sampled_image_branch(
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

    fn emit_sampled_image_op(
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

    #[allow(clippy::too_many_arguments)]
    fn emit_gather4_or_sampled_op(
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
    fn emit_gather4_4tap(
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
        let lod_nonneg = glsl2(writer, GLSL_F_MAX, f32_ty, lod_f, f_zero);
        let max_mip_f = writer.id();
        writer.op(OP_CONVERT_U_TO_F, &[f32_ty, max_mip_f, max_mip]);
        let lod_bounded = glsl2(writer, GLSL_F_MIN, f32_ty, lod_nonneg, max_mip_f);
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

    pub(super) fn emit_cube_resinfo_helper(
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
                FN_CONTROL_DONT_INLINE,
                helper.function_type,
            ],
        );
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, helper.slot_param]);
        let word1 = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, word1]);
        let mip = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, mip]);
        let is_array = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.bool_type, is_array]);

        self.emit_null_guard_fn(
            writer,
            u4,
            helper.slot_param,
            None,
            |s, w| Ok(s.construct_coord(w, u4, &[zero, zero, zero, zero])),
            |s, w, _valid_bb| {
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

    fn decode_is_storage_image(
        &self,
        writer: &mut Writer,
        word1: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let mask = self.constant(Ty::U32, STORAGE_IMAGE_FLAG, offset)?;
        let masked = writer.id();
        writer.op(OP_BITWISE_AND, &[self.u32_type, masked, word1, mask]);
        let is_storage = writer.id();
        writer.op(OP_I_NOT_EQUAL, &[self.bool_type, is_storage, masked, self.zero]);
        Ok(is_storage)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_storage_format_dispatch(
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
        writer.op(OP_ACCESS_CHAIN, &[r_st.element, r_el, r_st.variable, slot_param]);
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
        writer.op(OP_ACCESS_CHAIN, &[u_st.element, u_el, u_st.variable, slot_param]);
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
        writer.op(OP_ACCESS_CHAIN, &[s_st.element, s_el, s_st.variable, slot_param]);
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
        writer.op(OP_ACCESS_CHAIN, &[f_st.element, f_el, f_st.variable, slot_param]);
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
        writer.op(
            OP_PHI,
            &[u4, out, r_res, r32ui_bb, not_r_res, mid_merge],
        );
        (out, outer_merge)
    }

    pub(super) fn emit_noncube_resinfo_helper(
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
                FN_CONTROL_DONT_INLINE,
                helper.function_type,
            ],
        );
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, helper.slot_param]);
        let word1 = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, word1]);
        let mip = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, mip]);

        self.emit_null_guard_fn(
            writer,
            u4,
            helper.slot_param,
            None,
            |s, w| Ok(s.construct_coord(w, u4, &[zero, zero, zero, zero])),
            |s, w, _valid_bb| {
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
                    let is_storage = s.decode_is_storage_image(w, word1, 0)?;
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

    pub(super) fn emit_load_helper(
        &self,
        writer: &mut Writer,
        shape: ImageShape,
        helper: LoadHelperIds,
    ) -> Result<(), ShaderError> {
        let u4 = self.uvec4_type.expect("uvec4 for image_load");
        let i4 = self.ivec4_type.expect("ivec4 for image_load");
        let v4 = self.texel_type.expect("v4float for image_load");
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
                FN_CONTROL_DONT_INLINE,
                helper.function_type,
            ],
        );
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, helper.slot_param]);
        let word1 = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, word1]);
        let clamped_coord = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[coord_ty, clamped_coord]);

        let entry = writer.id();
        writer.op(OP_LABEL, &[entry]);
        let slot_nonzero = writer.id();
        writer.op(
            OP_I_NOT_EQUAL,
            &[self.bool_type, slot_nonzero, helper.slot_param, self.zero],
        );
        let flags = self.decode_rsrc_format(writer, word1, 0, true)?;

        let emit_sampled = |w: &mut Writer| -> (u32, u32) {
            let is_stencil = self.logical_and(w, slot_nonzero, flags.is_stencil);
            let is_uint = self.logical_and(w, slot_nonzero, flags.is_any_uint);
            let is_sint = self.logical_and(w, slot_nonzero, flags.is_sint);

            let uint_bb = w.id();
            let non_uint_bb = w.id();
            let outer_merge = w.id();
            w.op(OP_SELECTION_MERGE, &[outer_merge, 0]);
            w.op(OP_BRANCH_CONDITIONAL, &[is_uint, uint_bb, non_uint_bb]);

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
                    self.zero,
                ],
            );
            let uint_res = self.swizzle_stencil_uvec4(w, is_stencil, u_fetched);
            w.op(OP_BRANCH, &[outer_merge]);

            w.op(OP_LABEL, &[non_uint_bb]);
            let sint_bb = w.id();
            let float_bb = w.id();
            let inner_merge = w.id();
            w.op(OP_SELECTION_MERGE, &[inner_merge, 0]);
            w.op(OP_BRANCH_CONDITIONAL, &[is_sint, sint_bb, float_bb]);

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
                    self.zero,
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
                    self.zero,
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

        let out = if let Some(storage_ids) = helper.storage {
            let is_storage_bit = self.decode_is_storage_image(writer, word1, 0)?;
            let is_storage = self.logical_and(writer, slot_nonzero, is_storage_bit);
            let storage_bb = writer.id();
            let sampled_bb = writer.id();
            let merge = writer.id();
            writer.op(OP_SELECTION_MERGE, &[merge, 0]);
            writer.op(OP_BRANCH_CONDITIONAL, &[is_storage, storage_bb, sampled_bb]);

            writer.op(OP_LABEL, &[storage_bb]);
            let (storage_res, storage_end) = self.emit_storage_format_dispatch(
                writer,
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
            writer.op(OP_BRANCH, &[merge]);

            writer.op(OP_LABEL, &[sampled_bb]);
            let (sampled_res, sampled_end) = emit_sampled(writer);
            writer.op(OP_BRANCH, &[merge]);

            writer.op(OP_LABEL, &[merge]);
            let out = writer.id();
            writer.op(
                OP_PHI,
                &[u4, out, storage_res, storage_end, sampled_res, sampled_end],
            );
            out
        } else {
            emit_sampled(writer).0
        };
        writer.op(OP_RETURN_VALUE, &[out]);
        writer.op(OP_FUNCTION_END, &[]);
        Ok(())
    }

    pub(super) fn emit_load_mip_helper(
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
                FN_CONTROL_DONT_INLINE,
                helper.function_type,
            ],
        );
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, helper.slot_param]);
        let word1 = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, word1]);
        let raw_coord = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[coord_ty, raw_coord]);
        let mip = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, mip]);

        self.emit_null_guard_fn(
            writer,
            u4,
            helper.slot_param,
            None,
            |_, _| Ok(u4_zero),
            |s, w, _valid_bb| {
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
                    let is_storage = s.decode_is_storage_image(w, word1, 0)?;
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

    pub(super) fn emit_noncube_sample_helper(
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
                FN_CONTROL_DONT_INLINE,
                sample.function_type,
            ],
        );
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, sample.slot_param]);
        let word1 = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, word1]);
        writer.op(
            OP_FUNCTION_PARAMETER,
            &[self.u32_type, sample.sampler_param],
        );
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

        let const_off_id = key.const_off.map(|xyz| match key.shape.offset_components() {
            1 => self.i32_constants[&xyz[0]],
            2 => self.ivec2_constants[&[xyz[0], xyz[1]]],
            _ => self.ivec3_constants[&xyz],
        });

        self.emit_null_guard_fn(
            writer,
            ret_ty,
            sample.slot_param,
            None,
            |s, w| s.emit_zero_ret(w, ret_ty),
            |s, w, _valid_bb| {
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

    pub(super) fn emit_cube_sample_helper(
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
                FN_CONTROL_DONT_INLINE,
                site.function_type,
            ],
        );
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, site.slot_param]);
        let word1 = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, word1]);
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, site.sampler_param]);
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
            site.slot_param,
            None,
            |s, w| s.emit_zero_ret(w, ret_ty),
            |s, w, _valid_bb| {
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
        check_image_common_flags(*dmask, true, *r128, *d16, true, *tfe, *lwe, offset)?;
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
            code: rsrc,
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
        let raw_coord = self.construct_coord(writer, coord_type, coords);
        let result = writer.id();
        writer.op(
            OP_FUNCTION_CALL,
            &[u4, result, helper.function, slot, word1, raw_coord, mip],
        );
        if *d16 {
            self.write_d16_uvec4_channels(writer, defined, inst, result, word1, *dmask, offset)
        } else {
            self.write_image_channels(writer, defined, inst, result, *dmask, offset, true)
        }
    }

    fn image_get_resinfo(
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
            ..
        } = &inst.fields
        else {
            return Err(ShaderError::Unsupported { offset, what: name });
        };
        if *a16 {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image a16",
            });
        }
        check_image_common_flags(*dmask, true, *r128, *d16, false, *tfe, *lwe, offset)?;
        if self.masked_image_refused(site, inst, true) {
            return Err(ShaderError::Unsupported {
                offset,
                what: "masked image load",
            });
        }
        let regs = flatten_image_addr(addr, 1, offset)?;
        let mip = self.image_coordinate(writer, defined, inst, regs[0], offset)?;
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
        if inst.writes.len() != dmask.count_ones() as usize {
            return Err(ShaderError::Unsupported {
                offset,
                what: "image write count",
            });
        }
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

        let u4 = self.uvec4_type.expect("uvec4 for resinfo");
        let res = writer.id();
        if u32::from(*dim) == IMAGE_DIM_CUBE {
            let helper = self.cube_resinfo_helper.ok_or(ShaderError::Unsupported {
                offset,
                what: "image set",
            })?;
            let is_array = self.is_cube_array_rsrc(writer, defined, inst, *rsrc, offset)?;
            writer.op(
                OP_FUNCTION_CALL,
                &[u4, res, helper.function, slot, word1, mip, is_array],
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
            writer.op(
                OP_FUNCTION_CALL,
                &[u4, res, helper.function, slot, word1, mip],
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
            let dst = self.slot(value, offset)?;
            let target = if self.uses_exec { writer.id() } else { dst };
            writer.op(OP_COPY_OBJECT, &[self.u32_type, target, cols[channel]]);
            self.finish_vector_pc_safe(writer, defined, inst, value, target, Ty::U32)?;
        }
        Ok(())
    }

    fn image_store_dispatch(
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
        check_image_common_flags(*dmask, true, *r128, *d16, true, *tfe, *lwe, offset)?;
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

    fn image_atomic(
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
        check_image_common_flags(0xF, false, *r128, *d16, false, *tfe, *lwe, offset)?;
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
        let Some(&func) = func_map.get(&(shape.index(), spec.spirv_op)) else {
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
        let slot_nonzero = writer.id();
        writer.op(
            OP_I_NOT_EQUAL,
            &[self.bool_type, slot_nonzero, slot, self.zero],
        );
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
            let slot64_nonzero = writer.id();
            writer.op(
                OP_I_NOT_EQUAL,
                &[self.bool_type, slot64_nonzero, slot64, self.zero],
            );
            (slot64, self.logical_and(writer, slot_nonzero, slot64_nonzero))
        } else {
            (slot, slot_nonzero)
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

    pub(super) fn image_store(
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

        let slot_nonzero = writer.id();
        writer.op(
            OP_I_NOT_EQUAL,
            &[self.bool_type, slot_nonzero, slot, self.zero],
        );
        let exec_guard = self.side_effect_guard(writer, defined, inst)?;
        let allowed = match exec_guard {
            Some(exec) => self.logical_and(writer, exec, slot_nonzero),
            None => slot_nonzero,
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
                    slot,
                    coord,
                    texel,
                    guard,
                ],
            );
        }
        Ok(())
    }
}

/// Flatten MIMG address operands (either a single sequential VGPR range or
/// NSA's explicit VGPR list with an optional trailing sequential range) into
/// ordered VGPR indices, verifying exact length `expected_dwords`.
fn flatten_image_addr(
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
fn check_image_common_flags(
    dmask: u8,
    allow_partial_dmask: bool,
    r128: bool,
    d16: bool,
    allow_d16: bool,
    tfe: bool,
    lwe: bool,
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
fn image_dim_refusal(dim: u8) -> &'static str {
    match dim {
        3 => "cube image",
        6 => "2D MSAA image",
        _ => "2D MSAA array image",
    }
}
