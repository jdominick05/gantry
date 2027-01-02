//! Pre-emission literal constant collection (`u32`, `f32`, `u64`) for the
//! SPIR-V constants section.

use super::alu_spec::{
    self, ABS_MASK, INF_BITS, MIN_NORMAL, MIX_SUBNORMAL_SCALE, MIX_U32S, SHIFT_MASK, SIGN_BIT, Ty,
    alu_spec,
};
use super::memory_helpers::{
    GlobalOp, LdsKind, MubufOp, ScratchOp, VSHARP_HALF_LIMIT, buffer_load_dwords,
    is_ds_wave_shuffle, is_lds, lds_access, parse_global, parse_scratch, s_buffer_dword_offset,
};
use super::typed_buffer::{
    is_runtime_format, mubuf_op, runtime_format_literals, typed_access, typed_literals,
};
use super::{
    CompareKind, FORMAT_R32_UINT, FORMAT_SINT_UNKNOWN, FORMAT_STENCIL_UINT, FORMAT_UINT_UNKNOWN,
    HalfCmp, IMAGE_DIM_CUBE, ImageAtomicOp, ImageShape, MEMORY_SEMANTICS_RELAXED, MimgOp,
    SCOPE_DEVICE, SCOPE_SUBGROUP, SCOPE_WORKGROUP, STORAGE_IMAGE_FLAG, TextureReflection,
    compare_spec, emit_stage, exec, half, inline_bits, inline_int, is_exec_reg, is_vcc_reg,
    omod_scale, operands, parse_mimg, sdwa_src_count, wide,
};
use crate::gfx10::{Dpp, Fields, Operand};
use crate::ir::Program;

/// Collect the literals the body needs, by the type each is used at: the
/// constants section comes before the function and cannot grow later.
pub(super) fn literals(program: &Program, is_graphics: bool) -> (Vec<u32>, Vec<u32>, Vec<u64>) {
    fn add(operand: &Operand, ty: Ty, u32s: &mut Vec<u32>, f32s: &mut Vec<u32>) {
        if let Some(bits) = inline_bits(operand) {
            match ty {
                Ty::U32 | Ty::Bool => u32s.push(bits),
                Ty::F32 => f32s.push(bits),
            }
        }
    }
    fn push_soffset_literal(soffset: &Operand, u32s: &mut Vec<u32>) {
        if let Operand::Const(code) = *soffset
            && code != 128
            && let Some(bits) = inline_int(code)
        {
            u32s.push(bits);
        }
    }
    // Used by conversions and mask arithmetic even when the program has no
    // such literal. 0xFFFF_FFFC is the dword-alignment mask every SMEM and
    // buffer address component is masked with.
    let mut u32s = vec![0, 1, 4, 0xFFFF_FFFC, u32::MAX];
    if exec::integer_mask_use(program, is_graphics).lane {
        // The per-lane bit extraction of an integer pair used as a wave
        // mask (#379) shifts by `lane & 31` and selects on `lane >= 32`.
        u32s.extend([31, 32]);
    }
    let mut f32s = vec![1.0f32.to_bits()];
    let mut u64s = Vec::new();
    for block in &program.blocks {
        for inst in &block.insts {
            let name = inst.name();
            let sources = operands(inst);
            if let Fields::Valu(value) = &inst.fields {
                let mix = name == "v_fma_mix_f32";
                if !mix && value.abs != 0 {
                    u32s.push(alu_spec::ABS_MASK);
                }
                if !mix && value.neg != 0 {
                    u32s.push(alu_spec::SIGN_BIT);
                }
                if value.clamp {
                    u32s.extend([alu_spec::INF_BITS, 1.0f32.to_bits()]);
                }
                if let Some(scale) = omod_scale(value.omod) {
                    f32s.push(scale);
                }
                if let Some(sdwa) = value.sdwa {
                    let src_count = sdwa_src_count(inst);
                    for i in 0..src_count {
                        let sel = sdwa.src_sel[i];
                        let sext = (sdwa.sext >> i) & 1 != 0;
                        match sel {
                            0..=3 => {
                                let shift = 8 * u32::from(sel);
                                u32s.push(0xFF);
                                if shift > 0 {
                                    u32s.push(shift);
                                }
                                if sext {
                                    u32s.push(24);
                                    if 24 > shift {
                                        u32s.push(24 - shift);
                                    }
                                }
                            }
                            4..=5 => {
                                let shift = 16 * u32::from(sel - 4);
                                u32s.push(0xFFFF);
                                if shift > 0 {
                                    u32s.push(shift);
                                }
                                if sext {
                                    u32s.push(16);
                                }
                            }
                            _ => {}
                        }
                    }
                    match sdwa.dst_sel {
                        0..=3 => {
                            let shift = 8 * u32::from(sdwa.dst_sel);
                            u32s.push(0xFF);
                            if shift > 0 {
                                u32s.push(shift);
                            }
                            if sdwa.dst_unused == 1 {
                                u32s.push(24);
                                if 24 > shift {
                                    u32s.push(24 - shift);
                                }
                            } else if sdwa.dst_unused == 2 {
                                u32s.push(!(0xFFu32 << shift));
                            }
                        }
                        4..=5 => {
                            let shift = 16 * u32::from(sdwa.dst_sel - 4);
                            u32s.push(0xFFFF);
                            if shift > 0 {
                                u32s.push(shift);
                            }
                            if sdwa.dst_unused == 1 {
                                u32s.push(16);
                            } else if sdwa.dst_unused == 2 {
                                u32s.push(!(0xFFFFu32 << shift));
                            }
                        }
                        _ => {}
                    }
                }
            }
            if half::is_half_op(name) || name == "v_interp_p2_f16" {
                // The p2's one rounding to f16 and the half it inserts use
                // the family's constants (RFC 0015 section 9).
                half::half_literals(inst, &mut u32s, &mut f32s, &mut u64s);
            }
            if wide::is_wide_op(name) {
                wide::wide_literals(inst, &mut u32s, &mut f32s, &mut u64s);
            }
            if let Fields::Valu(value) = &inst.fields
                && let Some(dpp) = value.dpp
            {
                // S7c: the source-lane formula's masks and shift amounts, and
                // the instruction's own static control. The row mask is
                // reduced to the rows this wave has (RFC 0007 section 3.2).
                u32s.extend(1..=16);
                u32s.extend([0xFFFF_FFF0, 0xFFFF_FFF8]);
                match dpp {
                    Dpp::Row {
                        ctrl,
                        row_mask,
                        bank_mask,
                        ..
                    } => {
                        let rows = if program.wave64 { 0xF } else { 0x3 };
                        u32s.push(u32::from(ctrl));
                        u32s.push(u32::from(row_mask) & rows);
                        u32s.push(u32::from(bank_mask));
                    }
                    Dpp::Lanes { sel, .. } => u32s.push(sel),
                }
                // A failed fetch selects a zero source of the base op's type.
                f32s.push(0);
            }
            match name {
                // A signed SMEM byte offset is added to the 64-bit address.
                // The ISA ignores the low two bits of an S_LOAD address, so
                // the addend is dword-aligned before it is collected. A
                // buffer load also checks every dword's offset against the
                // descriptor size, so those offsets are u32 constants.
                "s_load_dword"
                | "s_load_dwordx2"
                | "s_load_dwordx4"
                | "s_load_dwordx8"
                | "s_load_dwordx16"
                | "s_buffer_load_dword"
                | "s_buffer_load_dwordx2"
                | "s_buffer_load_dwordx4"
                | "s_buffer_load_dwordx8"
                | "s_buffer_load_dwordx16" => {
                    if let Fields::Smem {
                        offset, soffset, ..
                    } = &inst.fields
                    {
                        if name.starts_with("s_buffer_load") {
                            push_soffset_literal(soffset, &mut u32s);
                        } else {
                            u32s.push(16);
                        }
                        let aligned = *offset & !3;
                        if aligned != 0 {
                            u64s.push(i64::from(aligned) as u64);
                        }
                        // The address addend is dword-aligned, but the ISA's
                        // per-dword bound check uses the raw byte offset: a
                        // size that is not a multiple of 4 makes an unaligned
                        // offset at or past the size out of bounds.
                        for i in 0..buffer_load_dwords(name) {
                            u64s.push(s_buffer_dword_offset(*offset, i));
                        }
                        if buffer_load_dwords(name) != 0 {
                            // The V# address mask, the stride's shift and
                            // 14-bit mask, sign-extend shift, and canonical half limit.
                            u32s.extend([0xFFFF, 16, 0x3FFF]);
                            u64s.extend([0, 16, VSHARP_HALF_LIMIT, VSHARP_HALF_LIMIT - 1]);
                            // The limit moved by the immediate's low bits, which the
                            // address drops.
                            if *offset > 0 && *offset & 3 != 0 {
                                u64s.push(VSHARP_HALF_LIMIT + (*offset & 3) as u64);
                            }
                        }
                    }
                }
                name if is_lds(name) => {
                    if let Fields::Ds {
                        offset0, offset1, ..
                    } = &inst.fields
                    {
                        // Single-address forms carry a 16-bit byte offset that
                        // is added before the shift; pair forms carry two
                        // element-sized offsets added after it (RFC 0007
                        // section 5.3). The add-tid forms and the atomics are
                        // single-address. The array length and the shift by 2
                        // are collected by the LDS-aware emit call.
                        match lds_access(name) {
                            Some(access) if access.pair => {
                                u32s.push(u32::from(*offset0) * access.stride);
                                u32s.push(u32::from(*offset1) * access.stride);
                            }
                            _ => {
                                u32s.push(u32::from(*offset1) << 8 | u32::from(*offset0));
                            }
                        }
                        if let Some(access) = lds_access(name)
                            && matches!(access.kind, LdsKind::Subword(_))
                        {
                            u32s.extend([
                                0,
                                1,
                                2,
                                3,
                                8,
                                16,
                                24,
                                0xFF,
                                0xFFFF,
                                0x00FF_FFFF,
                                0xFFFF_FF00,
                                SCOPE_WORKGROUP,
                                MEMORY_SEMANTICS_RELAXED,
                            ]);
                            if access.d16_high.is_some() {
                                u32s.push(0xFFFF_0000);
                            }
                            u64s.push(4);
                        }
                    }
                }
                name if is_ds_wave_shuffle(name) => {
                    if let Fields::Ds {
                        offset0, offset1, ..
                    } = &inst.fields
                    {
                        let off16 = u32::from(*offset1) << 8 | u32::from(*offset0);
                        u32s.extend([
                            SCOPE_SUBGROUP,
                            2,
                            3,
                            31,
                            32,
                            64,
                            0xFF,
                            0xFFFF_FFE0,
                            0xFFFF_FFFC,
                            off16,
                            off16 & 0xFF,
                            off16 & 0x1F,
                            (off16 >> 5) & 0x1F,
                            (off16 >> 10) & 0x1F,
                        ]);
                    }
                }
                name if emit_stage::is_permlane(name) => {
                    if let Fields::Valu(v) = &inst.fields {
                        for s in v.src.iter().skip(1).take(2) {
                            add(s, Ty::U32, &mut u32s, &mut f32s);
                        }
                    }
                    u32s.extend([2, 7, 8, 15, 16, 0xFFFF_FFF0]);
                }
                _ if is_runtime_format(inst) => {
                    if let Fields::Buffer { soffset, .. } = &inst.fields {
                        push_soffset_literal(soffset, &mut u32s);
                    }
                    if let Some((op, _)) = typed_access(inst) {
                        runtime_format_literals(inst, op, &mut u32s, &mut f32s, &mut u64s);
                    }
                }
                _ if mubuf_op(inst).is_some() => {
                    let op = mubuf_op(inst).expect("checked");
                    if let Some((typed, row)) = typed_access(inst) {
                        typed_literals(row, typed.d16, &mut u32s, &mut f32s, &mut u64s);
                        if let Some(row) = row
                            && row.texel_bytes() >= 4
                            && row.component_align_bytes() < 4
                        {
                            u32s.extend([
                                0,
                                1,
                                2,
                                3,
                                4,
                                8,
                                16,
                                24,
                                31,
                                32,
                                0xFF,
                                0xFFFF,
                                0xFFFF_FFFE,
                                0x00FF_FFFF,
                                0xFFFF_FF00,
                                SCOPE_DEVICE,
                                MEMORY_SEMANTICS_RELAXED,
                            ]);
                            u64s.extend([2, 8, 0xFFFF_FFFF_FFFF_FFFE]);
                            if let Fields::Buffer { offset, .. } = &inst.fields {
                                u64s.push(u64::from(*offset & !1));
                            }
                        }
                    }
                    if let Fields::Buffer {
                        offset, soffset, ..
                    } = &inst.fields
                    {
                        push_soffset_literal(soffset, &mut u32s);
                        let access = op.access_bytes();
                        // V# decode constants (base_hi/stride and OOB_SELECT),
                        // plus u64 immediate, access width, dword alignment
                        // mask and 48-bit address limit.
                        u32s.extend([0, 2, 3, 4, 16, 28, 0xFFFF, 0x3FFF, 0xFFFF_FFFC]);
                        u64s.extend([
                            0,
                            1,
                            3,
                            4,
                            16,
                            u64::from(*offset),
                            u64::from(*offset & !3),
                            u64::from(access),
                            0xFFFF_FFFF_FFFF_FFFC,
                            VSHARP_HALF_LIMIT,
                        ]);
                        match op {
                            MubufOp::LoadSubword(_)
                            | MubufOp::StoreSubword { .. }
                            | MubufOp::LoadSubwordD16 { .. }
                            | MubufOp::StoreSubwordD16 { .. } => {
                                u32s.extend([
                                    0,
                                    1,
                                    3,
                                    8,
                                    16,
                                    24,
                                    0xFF,
                                    0xFFFF,
                                    0x00FF_FFFF,
                                    0xFFFF_FF00,
                                    SCOPE_DEVICE,
                                    MEMORY_SEMANTICS_RELAXED,
                                ]);
                                if matches!(
                                    op,
                                    MubufOp::LoadSubwordD16 { .. }
                                        | MubufOp::StoreSubwordD16 { .. }
                                ) {
                                    u32s.push(0xFFFF_0000);
                                }
                            }
                            MubufOp::Atomic(_) => {
                                u32s.extend([0, SCOPE_DEVICE, MEMORY_SEMANTICS_RELAXED]);
                            }
                            MubufOp::LoadDwords(_) | MubufOp::StoreDwords(_) => {}
                        }
                    }
                }
                "image_load" => {
                    // RFC 0005's T# decode constants, the format-class dispatch
                    // constants, the stencil `.a` constant (`1`), the zero
                    // component of `uvec4_zero`, and the shift for packed `a16`.
                    u32s.extend([
                        0,
                        1,
                        2,
                        3,
                        20,
                        30,
                        0x1FF,
                        0x3FFF,
                        FORMAT_R32_UINT,
                        FORMAT_UINT_UNKNOWN,
                        FORMAT_STENCIL_UINT,
                        FORMAT_SINT_UNKNOWN,
                        STORAGE_IMAGE_FLAG,
                        TextureReflection::IMAGE_SLOTS - 1,
                        TextureReflection::STORAGE_IMAGE_SLOTS - 1,
                        SIGN_BIT,
                    ]);
                    if let Fields::Image { dim, a16, d16, .. } = &inst.fields {
                        if *d16 {
                            let (d16_u32, d16_f32) = alu_spec::AluOp::F32ToF16 {
                                rtz: false,
                                pack: true,
                            }
                            .constants();
                            u32s.extend(d16_u32);
                            u32s.extend([0xFFFF, 0xFFFF_8000, 0x7FFF]);
                            f32s.extend(d16_f32);
                        }
                        if let Some(shape) = ImageShape::from_mimg_dim(*dim) {
                            if *a16 {
                                u32s.push(0xFFFF);
                                if shape.components() >= 2 {
                                    u32s.push(16);
                                }
                            }
                            if matches!(
                                shape,
                                ImageShape::D2 | ImageShape::D2Array | ImageShape::D3
                            ) {
                                u32s.extend([14, 0xFFFF]);
                            }
                            if matches!(
                                shape,
                                ImageShape::D1Array | ImageShape::D2Array | ImageShape::D3
                            ) {
                                u32s.push(0x1FFF);
                            }
                            if matches!(shape, ImageShape::D1Array | ImageShape::D2Array) {
                                u32s.push(16);
                            }
                        }
                    }
                }
                "image_load_mip" => {
                    u32s.extend([
                        0,
                        1,
                        2,
                        3,
                        20,
                        31,
                        0x1FF,
                        FORMAT_R32_UINT,
                        FORMAT_UINT_UNKNOWN,
                        FORMAT_STENCIL_UINT,
                        FORMAT_SINT_UNKNOWN,
                        STORAGE_IMAGE_FLAG,
                        TextureReflection::IMAGE_SLOTS - 1,
                        TextureReflection::STORAGE_IMAGE_SLOTS - 1,
                        SIGN_BIT,
                    ]);
                    if let Fields::Image { dim, a16, d16, .. } = &inst.fields {
                        if *a16 && ImageShape::from_mimg_dim(*dim).is_some() {
                            u32s.extend([0xFFFF, 16]);
                        }
                        if *d16 {
                            let (d16_u32, d16_f32) = alu_spec::AluOp::F32ToF16 {
                                rtz: false,
                                pack: true,
                            }
                            .constants();
                            u32s.extend(d16_u32);
                            u32s.extend([0xFFFF, 0xFFFF_8000, 0x7FFF]);
                            f32s.extend(d16_f32);
                        }
                    }
                }
                "image_store" | "image_store_mip" => {
                    u32s.extend([
                        20,
                        0x1FF,
                        FORMAT_R32_UINT,
                        FORMAT_UINT_UNKNOWN,
                        FORMAT_SINT_UNKNOWN,
                        TextureReflection::STORAGE_IMAGE_SLOTS - 1,
                        SIGN_BIT,
                    ]);
                    if let Fields::Image {
                        dim,
                        a16,
                        d16,
                        dmask,
                        ..
                    } = &inst.fields
                    {
                        if *dmask != 0xF {
                            f32s.push(0);
                        }
                        if *a16 && let Some(shape) = ImageShape::from_mimg_dim(*dim) {
                            let count = shape.components() + u8::from(name == "image_store_mip");
                            u32s.push(0xFFFF);
                            if count >= 2 {
                                u32s.push(16);
                            }
                        }
                        if *d16 {
                            let (d16_u32, d16_f32) = alu_spec::AluOp::F16ToF32.constants();
                            u32s.extend(d16_u32);
                            u32s.extend([0xFFFF, 16]);
                            f32s.extend(d16_f32);
                        }
                    }
                }
                "image_get_resinfo" => {
                    u32s.extend([
                        0,
                        1,
                        2,
                        3,
                        20,
                        28,
                        31,
                        7,
                        5,
                        0x1FF,
                        FORMAT_R32_UINT,
                        FORMAT_UINT_UNKNOWN,
                        FORMAT_STENCIL_UINT,
                        FORMAT_SINT_UNKNOWN,
                        STORAGE_IMAGE_FLAG,
                        TextureReflection::IMAGE_SLOTS - 1,
                        TextureReflection::STORAGE_IMAGE_SLOTS - 1,
                        SIGN_BIT,
                    ]);
                    if let Fields::Image { dim, a16, .. } = &inst.fields {
                        if u32::from(*dim) == IMAGE_DIM_CUBE {
                            u32s.push(6);
                        }
                        if *a16 {
                            u32s.push(0xFFFF);
                        }
                    }
                }
                "exp" => {
                    f32s.push(0);
                }
                name if parse_mimg(name).is_some() => {
                    let op = parse_mimg(name).expect("checked");
                    if matches!(op, MimgOp::GetLod | MimgOp::Sample(_) | MimgOp::Gather4(_)) {
                        u32s.extend([
                            0,
                            1,
                            20,
                            0x1FF,
                            FORMAT_R32_UINT,
                            FORMAT_UINT_UNKNOWN,
                            FORMAT_STENCIL_UINT,
                            FORMAT_SINT_UNKNOWN,
                            TextureReflection::IMAGE_SLOTS - 1,
                            TextureReflection::SAMPLER_SLOTS,
                            SIGN_BIT,
                        ]);
                    }
                    if let Fields::Image {
                        dmask,
                        dim,
                        a16,
                        d16,
                        ..
                    } = &inst.fields
                    {
                        f32s.push(0);
                        if matches!(
                            op,
                            MimgOp::Gather4(mods)
                                if !mods.bias && !mods.clamp && (mods.lod || mods.offset)
                        ) && matches!(
                            ImageShape::from_mimg_dim(*dim),
                            Some(ImageShape::D2 | ImageShape::D2Array)
                        ) {
                            u32s.extend([18, 26, 31]);
                            f32s.extend([0.5f32.to_bits(), 1.5f32.to_bits()]);
                        }
                        if u32::from(*dim) == IMAGE_DIM_CUBE {
                            u32s.extend([28, 7, 5]);
                            f32s.extend(
                                [1.5f32, 2.0, 8.0, 1.0, -1.0, 3.0, 4.0, 5.0]
                                    .into_iter()
                                    .map(f32::to_bits),
                            );
                        }
                        let needs_f16_addr = *a16 || matches!(op, MimgOp::Sample(m) if m.g16);
                        if needs_f16_addr {
                            match op {
                                MimgOp::GetLod | MimgOp::Sample(_) | MimgOp::Gather4(_) => {
                                    let (a16_u32, a16_f32) = alu_spec::AluOp::F16ToF32.constants();
                                    u32s.extend(a16_u32);
                                    u32s.extend([0xFFFF, 16]);
                                    f32s.extend(a16_f32);
                                }
                                MimgOp::Atomic(_) if *a16 => {
                                    u32s.extend([0xFFFF, 16]);
                                }
                                _ => {}
                            }
                        }
                        if *d16 && matches!(op, MimgOp::Sample(_) | MimgOp::Gather4(_)) {
                            let (d16_u32, d16_f32) = alu_spec::AluOp::F32ToF16 {
                                rtz: false,
                                pack: true,
                            }
                            .constants();
                            u32s.extend(d16_u32);
                            u32s.extend([0xFFFF, 0xFFFF_8000, 0x7FFF]);
                            f32s.extend(d16_f32);
                        }
                        if let MimgOp::Atomic(spec) = op {
                            u32s.extend([
                                0,
                                SCOPE_DEVICE,
                                MEMORY_SEMANTICS_RELAXED,
                                TextureReflection::STORAGE_IMAGE_SLOTS - 1,
                                SIGN_BIT,
                            ]);
                            if matches!(spec.op, ImageAtomicOp::Cas(_)) {
                                let wide = (!spec.compare_exchange && *dmask == 0x3)
                                    || (spec.compare_exchange && *dmask == 0xF);
                                if wide {
                                    u64s.extend([0, 1]);
                                    if spec.op.is_float_cas() {
                                        u64s.extend([
                                            0x7FFF_FFFF_FFFF_FFFF,
                                            0x7FF0_0000_0000_0000,
                                            0x8000_0000_0000_0000,
                                        ]);
                                    }
                                } else {
                                    u32s.push(1);
                                    if spec.op.is_float_cas() {
                                        u32s.extend([ABS_MASK, INF_BITS, SIGN_BIT]);
                                    }
                                }
                            }
                        }
                    }
                }
                name if parse_global(name).is_some() => {
                    let op = parse_global(name).expect("checked");
                    // The 12-bit signed immediate is added to the 64-bit
                    // address.
                    if let Fields::Flat { offset, .. } = &inst.fields
                        && *offset != 0
                    {
                        u64s.push(i64::from(*offset) as u64);
                    }
                    match op {
                        GlobalOp::LoadSubword(_) | GlobalOp::StoreSubword { .. } => {
                            u32s.extend([
                                0,
                                1,
                                3,
                                8,
                                16,
                                24,
                                0xFF,
                                0xFFFF,
                                0x00FF_FFFF,
                                0xFFFF_FF00,
                                SCOPE_DEVICE,
                                MEMORY_SEMANTICS_RELAXED,
                            ]);
                            u64s.extend([3, 4, 0xFFFF_FFFF_FFFF_FFFC]);
                        }
                        GlobalOp::Atomic(_) => {
                            u32s.extend([0, SCOPE_DEVICE, MEMORY_SEMANTICS_RELAXED]);
                        }
                        GlobalOp::LoadDwords(_) | GlobalOp::StoreDwords(_) => {}
                    }
                }
                name if parse_scratch(name).is_some() => {
                    let op = parse_scratch(name).expect("checked");
                    if let Fields::Flat { offset, .. } = &inst.fields
                        && *offset != 0
                    {
                        u32s.push(i32::from(*offset) as u32);
                    }
                    u32s.extend([0, 1, 2, 3, 4]);
                    if matches!(
                        op,
                        ScratchOp::LoadSubword(_) | ScratchOp::StoreSubword { .. }
                    ) {
                        u32s.extend([8, 16, 24, 0xFF, 0xFFFF, 0x00FF_FFFF, 0xFFFF_FF00]);
                        u64s.push(4);
                    }
                }
                "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => {
                    // The source and addend may be inline constants; the
                    // below-the-lane mask needs 31 and 32.
                    for source in sources.iter().take(2) {
                        add(source, Ty::U32, &mut u32s, &mut f32s);
                    }
                    u32s.extend([31, 32]);
                }
                "v_readlane_b32" | "v_writelane_b32" => {
                    // Source and lane index may be inline constants; the lane
                    // is masked to the wave width.
                    for source in sources.iter().take(2) {
                        add(source, Ty::U32, &mut u32s, &mut f32s);
                    }
                    u32s.extend([31, 63]);
                }
                "v_readfirstlane_b32" => {
                    if let Some(source) = sources.first() {
                        add(source, Ty::U32, &mut u32s, &mut f32s);
                    }
                }
                "v_mov_b32" | "s_mov_b32" => {
                    if let Some(source) = sources.first() {
                        add(source, Ty::U32, &mut u32s, &mut f32s);
                    }
                }
                "s_movk_i32" | "s_cmovk_i32" | "s_addk_i32" | "s_mulk_i32" => {
                    if let Fields::Sop { imm: Some(imm), .. } = &inst.fields {
                        u32s.push(i32::from(*imm as i16) as u32);
                    }
                }
                "s_bitset0_b32" | "s_bitset1_b32" => {
                    if let Some(source) = sources.first() {
                        add(source, Ty::U32, &mut u32s, &mut f32s);
                    }
                    u32s.extend([SHIFT_MASK, 1]);
                }
                "s_bitset0_b64" | "s_bitset1_b64" => {
                    if let Some(source) = sources.first() {
                        add(source, Ty::U32, &mut u32s, &mut f32s);
                    }
                    u32s.extend([31, 32, 63, 1]);
                }
                name if compare_spec(name).is_some() => {
                    let spec = compare_spec(name).expect("checked");
                    if spec.f64_cmp {
                        continue;
                    }
                    match spec.half {
                        Some(HalfCmp::F16) => {
                            half::half_literals(inst, &mut u32s, &mut f32s, &mut u64s);
                            if matches!(spec.kind, CompareKind::ClassF16) {
                                u32s.extend([0x0400, 0x0200, 2, 3, 4, 5, 6, 7, 8, 9]);
                                if let Some(mask) = sources.get(1) {
                                    add(mask, Ty::U32, &mut u32s, &mut f32s);
                                }
                            }
                        }
                        Some(HalfCmp::I16 | HalfCmp::U16) => {
                            u32s.extend([16, 0xFFFF]);
                            for source in sources.iter().take(2) {
                                if let Some(half) = half::half_constant(source) {
                                    u32s.push(half);
                                }
                                if let Operand::Literal(bits) = source {
                                    u32s.push(bits >> 16);
                                }
                                if let Some(bits) = inline_bits(source) {
                                    u32s.push(bits);
                                }
                            }
                        }
                        None if name.starts_with("s_cmpk_") => {
                            if let Some(source) = sources.first() {
                                add(source, spec.args[0], &mut u32s, &mut f32s);
                            }
                            if let Fields::Sop { imm: Some(imm), .. } = &inst.fields {
                                let bits = if spec.signed_imm {
                                    i32::from(*imm as i16) as u32
                                } else {
                                    u32::from(*imm)
                                };
                                u32s.push(bits);
                            }
                        }
                        None => {
                            for (source, ty) in sources.iter().zip(spec.args) {
                                add(source, ty, &mut u32s, &mut f32s);
                            }
                            match spec.kind {
                                CompareKind::ClassF32 => {
                                    u32s.extend([
                                        ABS_MASK,
                                        INF_BITS,
                                        0x0080_0000,
                                        0x0040_0000,
                                        1,
                                        2,
                                        3,
                                        4,
                                        5,
                                        6,
                                        7,
                                        8,
                                        9,
                                    ]);
                                }
                                CompareKind::BitCmp { .. } => {
                                    u32s.extend([SHIFT_MASK, 1]);
                                }
                                CompareKind::Op(_)
                                | CompareKind::Const(_)
                                | CompareKind::Ordered { .. }
                                | CompareKind::ClassF16
                                | CompareKind::ClassF64 => {}
                            }
                        }
                    }
                }
                "v_cndmask_b32" | "s_cselect_b32" | "s_cmov_b32" => {
                    for source in sources.iter().take(2) {
                        add(source, Ty::U32, &mut u32s, &mut f32s);
                    }
                }
                "s_cselect_b64" | "s_cmov_b64" | "s_xor_b64" => {
                    // An inline integer source is the sign-extended 64-bit
                    // operand `wide_pair` reads; a register pair or a
                    // literal needs no constant (the literal is refused).
                    for source in sources.iter().take(2) {
                        if let Some((lo, hi)) = wide::inline_int64(source) {
                            u32s.extend([lo, hi]);
                        }
                    }
                }
                "s_wqm_b32" => {
                    if let Some(source) = sources.first() {
                        add(source, Ty::U32, &mut u32s, &mut f32s);
                    }
                }
                "s_wqm_b64" => {
                    if let Some(source) = sources.first()
                        && let Some((lo, hi)) = wide::inline_int64(source)
                    {
                        u32s.extend([lo, hi]);
                    }
                }
                "s_mov_b64" | "s_not_b64" | "s_and_b64" | "s_or_b64" | "s_andn2_b64"
                | "s_orn2_b64" | "s_nand_b64" | "s_nor_b64" | "s_xnor_b64"
                | "s_andn1_wrexec_b64" | "s_andn2_wrexec_b64" => {
                    // An inline integer source of a mask conversion is the
                    // sign-extended 64-bit operand the bit extraction reads;
                    // a register pair needs no constant. (31 and 32, for the
                    // extraction itself, are registered with the base set
                    // above exactly when a conversion needs the lane.)
                    for source in sources.iter().take(2) {
                        if let Some((lo, hi)) = wide::inline_int64(source) {
                            u32s.extend([lo, hi]);
                        }
                    }
                    if name == "s_mov_b64"
                        && !inst
                            .writes
                            .iter()
                            .any(|(reg, _)| is_exec_reg(*reg) || is_vcc_reg(*reg))
                        && let Some(Operand::Literal(bits)) = sources.first()
                    {
                        u32s.push(*bits);
                    }
                }
                name if matches!(exec::saveexec_op(name), Some((_, false))) => {
                    if let Some(source) = sources.first()
                        && let Some((lo, hi)) = wide::inline_int64(source)
                    {
                        u32s.extend([lo, hi]);
                    }
                }
                "s_andn1_wrexec_b32" | "s_andn2_wrexec_b32" => {
                    if let Some(source) = sources.first() {
                        add(source, Ty::U32, &mut u32s, &mut f32s);
                    }
                }
                name if matches!(exec::saveexec_op(name), Some((_, true))) => {
                    if let Some(source) = sources.first() {
                        add(source, Ty::U32, &mut u32s, &mut f32s);
                    }
                }
                "s_cmp_eq_u64" | "s_cmp_lg_u64" => {
                    for source in sources.iter().take(2) {
                        if let Operand::Literal(bits) = *source {
                            u32s.push(bits);
                        } else if let Some((lo, hi)) = wide::inline_int64(source) {
                            u32s.extend([lo, hi]);
                        }
                    }
                }
                "s_bitcmp0_b64" | "s_bitcmp1_b64" => {
                    if let Some(src0) = sources.first() {
                        if let Operand::Literal(bits) = *src0 {
                            u32s.push(bits);
                        } else if let Some((lo, hi)) = wide::inline_int64(src0) {
                            u32s.extend([lo, hi]);
                        }
                    }
                    if let Some(src1) = sources.get(1) {
                        add(src1, Ty::U32, &mut u32s, &mut f32s);
                    }
                    u32s.extend([SHIFT_MASK, 32, 1]);
                }
                name if emit_stage::is_dot_op(name) => {
                    emit_stage::dot_literals(inst, &mut u32s, &mut f32s, &mut u64s);
                }
                name if emit_stage::is_wide_media_op(name) => {
                    emit_stage::wide_media_literals(inst, &mut u32s);
                }
                "v_fmac_f32" => {
                    for source in sources.iter().take(2) {
                        add(source, Ty::F32, &mut u32s, &mut f32s);
                    }
                }
                "v_fmac_legacy_f32" => {
                    for source in sources.iter().take(2) {
                        add(source, Ty::F32, &mut u32s, &mut f32s);
                    }
                    u32s.extend([ABS_MASK, SIGN_BIT, MIN_NORMAL]);
                    f32s.extend([0.0f32.to_bits(), MIN_NORMAL]);
                }
                "v_mac_f32" => {
                    // The legacy multiply-add flushes denormals, so it needs
                    // the sign bit and the smallest normal as constants.
                    for source in sources.iter().take(2) {
                        add(source, Ty::F32, &mut u32s, &mut f32s);
                    }
                    u32s.push(SIGN_BIT);
                    f32s.push(MIN_NORMAL);
                }
                "v_fma_mix_f32" => {
                    // A source whose opsel_hi bit is clear is an f32 operand;
                    // the bit is set exactly when the source is one f16 half
                    // (or inline/literal f16 constant) and is read as u32 bits.
                    if let Fields::Valu(value) = &inst.fields {
                        for (i, source) in value.src.iter().take(3).enumerate() {
                            if value.opsel_hi >> i & 1 == 0 {
                                add(source, Ty::F32, &mut u32s, &mut f32s);
                            } else {
                                if let Some(half) = half::half_constant(source) {
                                    u32s.push(half);
                                }
                                if let Operand::Literal(bits) = source {
                                    u32s.push(bits >> 16);
                                }
                                if let Some(bits) = inline_bits(source) {
                                    u32s.push(bits);
                                }
                            }
                        }
                    }
                    u32s.extend(MIX_U32S);
                    f32s.push(MIX_SUBNORMAL_SCALE);
                }
                name if alu_spec(name).is_some() => {
                    let spec = alu_spec(name).expect("checked");
                    for (source, ty) in sources.iter().zip(spec.args) {
                        add(source, *ty, &mut u32s, &mut f32s);
                    }
                    if (matches!(
                        spec.op,
                        alu_spec::AluOp::F16ToF32 | alu_spec::AluOp::PackF16
                    ) && matches!(&inst.fields, Fields::Valu(v) if v.opsel != 0))
                        || (matches!(
                            spec.op,
                            alu_spec::AluOp::F16ToF32 | alu_spec::AluOp::PackF16
                        ) && sources
                            .iter()
                            .take(spec.args.len())
                            .any(|s| matches!(s, Operand::Const(240..=248))))
                    {
                        for source in sources.iter().take(spec.args.len()) {
                            if let Some(half) = half::half_constant(source) {
                                u32s.push(half);
                            }
                            if let Operand::Literal(bits) = source {
                                u32s.push(bits >> 16);
                            }
                            if matches!(source, Operand::Const(193..=208)) {
                                u32s.push(0xFFFF);
                            }
                        }
                    }
                    if let Fields::Valu(v) = &inst.fields
                        && v.clamp
                    {
                        if matches!(name, "v_add_nc_i32" | "v_sub_nc_i32") {
                            u32s.extend([0x8000_0000, 0x7FFF_FFFF]);
                        }
                        if let alu_spec::AluOp::MulMad24 { signed, .. } = spec.op {
                            if signed {
                                u64s.extend([0xFFFF_FFFF_8000_0000, 0x0000_0000_7FFF_FFFF]);
                            } else {
                                u64s.push(0x0000_0000_FFFF_FFFF);
                            }
                        }
                    }
                    if matches!(spec.op, alu_spec::AluOp::F32ToF16 { pack: false, .. })
                        && matches!(&inst.fields, Fields::Valu(v) if v.opsel & 8 != 0)
                    {
                        u32s.push(0xFFFF);
                    }
                    let (more_u32s, more_f32s) = spec.op.constants();
                    u32s.extend(more_u32s);
                    f32s.extend(more_f32s);
                    u64s.extend_from_slice(spec.op.u64_constants());
                }
                _ => {}
            }
        }
    }
    u32s.sort_unstable();
    u32s.dedup();
    f32s.sort_unstable();
    f32s.dedup();
    u64s.sort_unstable();
    u64s.dedup();
    (u32s, f32s, u64s)
}
