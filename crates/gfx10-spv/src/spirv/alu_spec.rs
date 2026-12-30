use super::{bool_pair, inline_bits, is_exec_reg, is_vcc_reg, mask_operand, operands};
use crate::gfx10::Operand;
use crate::ir::{Inst, Program, Reg, Value};
use std::collections::{HashMap, HashSet};

/// The type a value carries. The IR is untyped dwords; the opcode decides.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Ty {
    U32,
    F32,
    Bool,
}

#[derive(Clone, Copy)]
pub(super) enum AluOp {
    Core(u32),
    Ext(u32),
    /// `v_rcp_f32` / `v_rcp_iflag_f32`: `1.0 / x`, since GLSL.std.450 has no
    /// reciprocal. The RDNA2 ISA gives both the same formula
    /// (`D.f = 1.0 / S0.f`) with denormals flushed (`v_rcp_f32`: "Denormals
    /// are flushed", so a denormal operand reads as signed zero and a
    /// denormal quotient flushes to signed zero); the one documented
    /// difference is exception behaviour (`v_rcp_iflag_f32` "can raise
    /// integer DIV_BY_ZERO exception but cannot raise floating-point
    /// exceptions", in the integer-reciprocal macro), which no SPIR-V
    /// execution mode here models, so both lower to the same flushed
    /// `OpFDiv`.
    Recip,
    /// A variable shift (`OpShift*`). The hardware reads only bits 4:0 of
    /// the amount; SPIR-V leaves a shift by 32 or more undefined, so the
    /// amount is masked with 31 first.
    Shift(u32),
    /// GLSL `Sin`/`Cos` of an operand in revolutions: `v_sin_f32` is
    /// `sin(S0 * 2 * PI)` (VOP1 53, `v_cos_f32` 54). The operand is reduced
    /// to a quadrant first, so a huge revolution count does not overflow the
    /// radians and the angle handed to GLSL stays inside the range where
    /// Vulkan bounds `Sin`/`Cos`.
    Revolutions(u32),
    /// `v_mul_legacy_f32` (VOP2 0x007): the legacy multiply. A denormal
    /// operand or result is flushed to signed zero, as the hardware does;
    /// `v_mul_f32` is not legacy and stays a plain `OpFMul`.
    LegacyMul,
    /// `v_fma_legacy_f32` (VOP3 0x140): legacy fused multiply-add (AMD RDNA 2
    /// ISA Reference Guide section 12.12). Single-rounding FMA with the DX9
    /// zero rule (`±0.0 * anything = +0.0`, so `±0.0 * x + c = +0.0 + c`).
    LegacyFma,
    /// `v_mad_f32` (VOP3 0x141): the legacy multiply-add. It is unfused -
    /// the product is rounded (and flushed) before the add - where
    /// `v_fma_f32` rounds once.
    UnfusedMad,
    /// A float-to-integer conversion that saturates and turns NaN into 0,
    /// as `v_cvt_u32_f32`/`v_cvt_i32_f32` do (VOP1 7, 8). `OpConvertFTo*`
    /// is undefined for both.
    Saturate(Saturation),
    /// `v_cvt_f32_ubyte0..3`: the selected byte, shifted down and converted
    /// as unsigned. `shift` is 0, 8, 16 or 24 (VOP1 0x11..0x14).
    Byte(u32),
    /// `v_bfe_u32` (VOP3 0x148): `(src >> offset[4:0]) & ((1 << width[4:0])
    /// - 1)`, the ISA's logical shift followed by a mask. Both fields are 5
    /// bits (a width of 32 wraps to 0), and a field that runs past bit 31
    /// keeps the hardware's result, so the lowering is not
    /// `OpBitFieldUExtract` (which leaves offset + width > 32 undefined).
    BitField {
        signed: bool,
        scalar: bool,
    },
    /// `v_mul_u32_u24`, `v_mul_i32_i24`, `v_mad_u32_u24`, `v_mad_i32_i24`:
    /// 24-bit multiply (zero- or sign-extended from bits 23:0) with optional
    /// 32-bit addend.
    MulMad24 {
        signed: bool,
        mad: bool,
    },
    /// `v_mul_hi_u32_u24`, `v_mul_hi_i32_i24`: high 32 bits of 24x24->48
    /// multiply (AMD RDNA 2 section 12.7).
    MulHi24 {
        signed: bool,
    },
    /// `v_sad_u8`, `v_sad_hi_u8`, `v_sad_u16`, `v_sad_u32`, `v_msad_u8`:
    /// sum of absolute differences plus 32-bit accumulator.
    Sad(super::emit_stage::SadOp),
    /// `v_lerp_u8`: per-byte `(S0.u8[i] + S1.u8[i] + (S2.u8[i] & 1)) >> 1`.
    LerpU8,
    /// `v_sat_pk_u8_i16`: saturate two signed 16-bit lanes to `[0, 255]` and
    /// pack into bits `[15:0]`.
    SatPkU8I16,
    /// `v_lshl_add_u32` (VOP3 0x346): `(src0 << (src1 & 31)) + src2`.
    /// The hardware reads only bits 4:0 of the shift amount.
    LshlAdd,
    /// `v_add_lshl_u32` (VOP3 0x347): `((src0 + src1) << (src2 & 31))`,
    /// 32-bit wrap on the sum before the shift. The hardware reads only
    /// bits 4:0 of the shift amount.
    AddLshl,
    /// `v_med3_f32` (VOP3 0x157): GFX10.3/RDNA2 32-bit float median with
    /// `-0.0 < +0.0` total ordering and `v_min3_f32` fallback when any operand
    /// is NaN.
    Med3,
    /// `v_min3_*` / `v_max3_*`: two nested binary GLSL.std.450 min/max ops
    /// (`NMin`/`NMax` for float, `UMin`/`SMin`/`UMax`/`SMax` for integer).
    ExtPair(u32),
    /// `v_med3_i32` / `v_med3_u32`: integer median via signed or unsigned
    /// GLSL min/max.
    Med3Int {
        signed: bool,
    },
    /// `v_add3_u32`: `(S0 + S1) + S2` wrapping 32-bit sum.
    Add3,
    /// Three-input bitwise / shift-or / xor-add ops (`v_and_or_b32`,
    /// `v_or3_b32`, `v_lshl_or_b32`, `v_xad_u32`).
    Logic3(Logic3Op),
    /// Negated two-input scalar bitwise ops (`s_andn2_b32`, `s_orn2_b32`,
    /// `s_nand_b32`, `s_nor_b32`, `s_xnor_b32`).
    LogicNeg(LogicNegOp),
    /// High 32 bits of 32x32->64 integer product (`{v,s}_mul_hi_{u,i}32`).
    MulHi {
        signed: bool,
    },
    /// `v_bfi_b32`: `(S0 & S1) | (!S0 & S2)`.
    Bfi,
    /// `s_bfm_b32`: `((1 << (S0 & 31)) - 1) << (S1 & 31)`.
    Bfm,
    /// `v_bcnt_u32_b32`: `count_ones(S0) + S1`.
    BcntAdd,
    /// Leading zero/sign bit index (`v_ffbh_u32`, `s_flbit_i32_b32`,
    /// `v_ffbh_i32`), returning `-1` when no target bit exists.
    FindBitMsb {
        signed: bool,
    },
    /// `v_perm_b32`: byte-select / sign-extend / constant permute across
    /// `{S0, S1}`.
    Perm,
    /// `v_alignbit_b32` / `v_alignbyte_b32`: 64-bit funnel right-shift over
    /// `{S0, S1}`.
    Align64 {
        byte: bool,
    },
    /// `v_cvt_f32_f16`: convert low 16 bits from IEEE-754 half to `f32`.
    F16ToF32,
    /// `v_cvt_f16_f32` (RNE) and `v_cvt_pkrtz_f16_f32` (RTZ, packed).
    F32ToF16 {
        rtz: bool,
        pack: bool,
    },
    /// `v_cvt_pk_u8_f32`: clamp `S0.f32` to `[0.0, 255.0]` (NaN -> 0), round
    /// RNE to `u8`, and pack into byte lane `S1.u32 & 3` of `S2.u32`.
    CvtPkU8F32,
    /// `v_pack_b32_f16`: pack two low 16-bit halves `(S0[15:0], S1[15:0])`.
    PackF16,
    /// `v_ldexp_f32`: scale `S0.f32` by `2^S1.i32`.
    Ldexp,
    /// `v_frexp_mant_f32` / `v_frexp_exp_i32_f32`.
    Frexp {
        exp: bool,
    },
    /// `v_cvt_flr_i32_f32` (`floor(S0)`) and `v_cvt_rpi_i32_f32`
    /// (`floor(S0 + 0.5)`), saturating to `i32` with NaN -> 0.
    CvtRoundI32 {
        half_up: bool,
    },
    /// `s_lshl{1..4}_add_u32`: `(S0 << k) + S1`.
    LshlConstAdd(u32),
    /// `s_addc_u32`/`s_subb_u32` (SOP2 4, 5): `S0 op S1 op SCC`, the
    /// incoming SCC as a 0/1 carry or borrow applied after the first
    /// operation (`OpIAdd` or `OpISub`).
    WithCarry(u32),
    /// `s_pack_ll_b32_b16`, `s_pack_lh_b32_b16`, `s_pack_hh_b32_b16`.
    PackB16(super::emit_stage::PackB16),
    /// `s_sext_i32_i8` (`shift = 24`) and `s_sext_i32_i16` (`shift = 16`).
    Sext(u32),
    /// `s_absdiff_i32`: `abs(S0.i - S1.i)`, 32-bit wrapping difference.
    AbsDiffI32,
    /// `s_bcnt0_i32_b32`: `count_zeros(S0)`.
    Bcnt0,
    /// `s_ff0_i32_b32`: least-significant 0-bit position (`-1` if all ones).
    Ff0,
    /// `s_quadmask_b32`: collapse each 4-bit nibble to 1 bit in `[7:0]`.
    QuadMask32,
    /// GFX10.3 cube map ALU (`v_cubeid_f32`, `v_cubesc_f32`, `v_cubetc_f32`,
    /// `v_cubema_f32`) over `(x, y, z)`.
    Cube(CubeOp),
}

#[derive(Clone, Copy)]
pub(super) enum CubeOp {
    Id,
    Sc,
    Tc,
    Ma,
}

#[derive(Clone, Copy)]
pub(super) enum Logic3Op {
    AndOr,
    Or3,
    Xor3,
    LshlOr,
    Xad,
}

#[derive(Clone, Copy)]
pub(super) enum LogicNegOp {
    AndN2,
    OrN2,
    Nand,
    Nor,
    Xnor,
}

/// How a scalar ALU opcode sets SCC, for the opcodes whose flag is computed.
/// The GFX10 ISA gives each a different rule; every other scalar writer of
/// SCC is refused when its flag is live ("scc after arithmetic").
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum SccRule {
    /// `s_add_u32`, `s_addc_u32`: the unsigned carry out of bit 31,
    /// `S0 + S1 (+ SCC) >= 2^32`.
    Carry,
    /// `s_sub_u32`, `s_subb_u32`: the unsigned borrow, `S1 (+ SCC) > S0`.
    Borrow,
    /// `s_add_i32`, `s_addk_i32`: signed overflow, both operands of one sign and
    /// the result of the other.
    AddOverflow,
    /// `s_sub_i32`: signed overflow, operands of different signs and the
    /// result's sign not the first operand's.
    SubOverflow,
    /// The logical / bitfield / count forms: `D != 0`.
    Nonzero,
    /// `s_min_u32`: `S0 <u S1`.
    MinU,
    /// `s_max_u32`: `S0 >u S1`.
    MaxU,
    /// `s_lshl{1..4}_add_u32`: `u64(S0) << k + u64(S1) >= 2^32`.
    LshlAddOverflow(u32),
}

/// The SCC rule of a scalar opcode, or `None` when its flag is not computed.
pub(super) fn scc_rule(name: &str) -> Option<SccRule> {
    Some(match name {
        "s_add_u32" | "s_addc_u32" => SccRule::Carry,
        "s_sub_u32" | "s_subb_u32" => SccRule::Borrow,
        "s_add_i32" | "s_addk_i32" => SccRule::AddOverflow,
        "s_sub_i32" => SccRule::SubOverflow,
        "s_and_b32" | "s_or_b32" | "s_xor_b32" | "s_not_b32" | "s_andn2_b32" | "s_orn2_b32"
        | "s_nand_b32" | "s_nor_b32" | "s_xnor_b32" | "s_bfe_u32" | "s_bfe_i32"
        | "s_absdiff_i32" | "s_bcnt0_i32_b32" | "s_bcnt1_i32_b32" | "s_quadmask_b32" => {
            SccRule::Nonzero
        }
        // The 64-bit forms (spirv/wide.rs): `D != 0` over both dwords.
        "s_lshl_b64" | "s_lshr_b64" | "s_ashr_i64" | "s_bfe_u64" | "s_bfe_i64"
        | "s_bcnt0_i32_b64" | "s_bcnt1_i32_b64" | "s_quadmask_b64" => SccRule::Nonzero,
        "s_min_u32" => SccRule::MinU,
        "s_max_u32" => SccRule::MaxU,
        "s_lshl1_add_u32" => SccRule::LshlAddOverflow(1),
        "s_lshl2_add_u32" => SccRule::LshlAddOverflow(2),
        "s_lshl3_add_u32" => SccRule::LshlAddOverflow(3),
        "s_lshl4_add_u32" => SccRule::LshlAddOverflow(4),
        _ => return None,
    })
}

/// The amount mask of a 32-bit variable shift.
pub(super) const SHIFT_MASK: u32 = 31;

/// The field masks of `v_bfe_u32`: the ISA takes a 5-bit offset from `src1`
/// bits 4:0 and a 5-bit width from `src2` bits 4:0, so a width of 32 wraps to
/// 0 (an empty field).
pub(super) const BFE_FIELD_MASK: u32 = 31;

/// The product mask of `v_mad_u32_u24`.
pub(super) const MAD24_MASK: u32 = 0x00FF_FFFF;

/// 2^-126 as f32 bits, the smallest normal. A value below it is a denormal,
/// which the legacy float ops flush to signed zero. Both zeros are below it
/// too, and flushing a zero restores the same zero, so the test catches them
/// without a special case.
pub(super) const MIN_NORMAL: u32 = 0x0080_0000;

/// The f32 sign bit: a flushed denormal keeps the source sign.
pub(super) const SIGN_BIT: u32 = 0x8000_0000;

/// Bit masks for IEEE-754 f32 NaN detection in `v_med3_f32`: `(bits &
/// ABS_MASK) > INF_BITS` is true iff `bits` is NaN, and `CANONICAL_QNAN` is
/// returned when all three inputs are NaN.
pub(super) const ABS_MASK: u32 = 0x7FFF_FFFF;
pub(super) const INF_BITS: u32 = 0x7F80_0000;
pub(super) const CANONICAL_QNAN: u32 = 0x7FC0_0000;

/// Four quadrants per revolution: `fract(x) * 4` lands in `[0, 4)`.
pub(super) const QUADRANTS: u32 = 4.0f32.to_bits();

/// Half a turn in radians. The quadrant reduction hands GLSL `Sin`/`Cos` an
/// angle in `[0, pi/2]`, inside the `[-pi, pi]` range over which Vulkan
/// bounds them by 2^-11.
pub(super) const HALF_PI: u32 = std::f32::consts::FRAC_PI_2.to_bits();

/// The u32 constants the f16 half of a `v_fma_mix_f32` source needs: the
/// 16-bit mask, the half-shift, the sign/mantissa fields, the normal
/// exponent bias, the exponent shift and its top value, and the infinity and
/// quiet-NaN patterns.
pub(super) const MIX_U32S: [u32; 11] = [
    0xFFFF,
    16,
    0x8000,
    0x7FFF,
    0x3FF,
    0x1C000,
    10,
    13,
    31,
    0x7F80_0000,
    0x7FC0_0000,
];

/// 2^-24 as f32 bits: the value of one subnormal f16 mantissa step.
pub(super) const MIX_SUBNORMAL_SCALE: u32 = 0x3380_0000;

/// The bounds of a saturating float-to-integer conversion. Each is an exact
/// f32. The integer maximum is not (4294967295.0 rounds up to 2^32), so the
/// clamp stops at `high`, the largest f32 below `limit`, which converts in
/// range; no f32 lies between the two, so an input at or past `limit` is the
/// only one whose clamped conversion is wrong, and a compare selects `max`.
#[derive(Clone, Copy)]
pub(super) struct Saturation {
    /// `OpConvertFToU` or `OpConvertFToS`.
    pub(super) convert: u32,
    /// The smallest result, as a float: 0.0 or -2^31.
    pub(super) low: f32,
    /// The largest f32 below `limit`: 2^32 - 256 or 2^31 - 128.
    pub(super) high: f32,
    /// 2^32 or 2^31: from here up the result is `max`.
    pub(super) limit: f32,
    /// `u32::MAX` or `i32::MAX`, which no f32 converts to exactly.
    pub(super) max: u32,
}

pub(super) const TO_U32: Saturation = Saturation {
    convert: 109,
    low: 0.0,
    high: 4_294_967_040.0,
    limit: 4_294_967_296.0,
    max: u32::MAX,
};

pub(super) const TO_I32: Saturation = Saturation {
    convert: 110,
    low: -2_147_483_648.0,
    high: 2_147_483_520.0,
    limit: 2_147_483_648.0,
    max: i32::MAX as u32,
};

impl AluOp {
    /// Constants the lowering needs besides its operands, as (u32 bits, f32
    /// bits). The constants section is written before the function, so the
    /// literal pre-pass collects these too.
    pub(super) fn constants(self) -> (Vec<u32>, Vec<u32>) {
        match self {
            AluOp::Shift(_) | AluOp::LshlAdd | AluOp::AddLshl => (vec![SHIFT_MASK], Vec::new()),
            // The legacy float ops need the smallest normal (the flush's
            // comparison bound) and the sign bit (the flushed zero's sign).
            // `v_mul_legacy_f32` also uses ABS_MASK for its `0.0 * anything`
            // bit check.
            AluOp::LegacyMul => (vec![ABS_MASK, SIGN_BIT], vec![MIN_NORMAL]),
            AluOp::LegacyFma => (
                vec![ABS_MASK, SIGN_BIT, MIN_NORMAL],
                vec![0.0f32.to_bits(), MIN_NORMAL],
            ),
            AluOp::UnfusedMad => (vec![SIGN_BIT], vec![MIN_NORMAL]),
            // The reciprocals flush a denormal operand and a denormal
            // quotient to signed zero.
            AluOp::Recip => (vec![SIGN_BIT], vec![MIN_NORMAL]),
            AluOp::Revolutions(_) => (vec![SIGN_BIT, 2, 3], vec![QUADRANTS, HALF_PI]),
            AluOp::Saturate(bounds) => (
                vec![bounds.max],
                [0.0, bounds.low, bounds.high, bounds.limit]
                    .iter()
                    .map(|value: &f32| value.to_bits())
                    .collect(),
            ),
            AluOp::Byte(shift) => (vec![0xFF, shift], Vec::new()),
            AluOp::BitField {
                signed: false,
                scalar: false,
            } => (vec![BFE_FIELD_MASK], Vec::new()),
            AluOp::BitField { .. } => (vec![BFE_FIELD_MASK, 16, 0x7F, 1, 32], Vec::new()),
            AluOp::MulMad24 { signed: false, .. } | AluOp::MulHi24 { signed: false } => {
                (vec![MAD24_MASK], Vec::new())
            }
            AluOp::MulMad24 { signed: true, .. } | AluOp::MulHi24 { signed: true } => {
                (vec![8], Vec::new())
            }
            AluOp::Sad(_) => (vec![0, 8, 16, 24, 0xFF, 0xFFFF, u32::MAX], Vec::new()),
            AluOp::LerpU8 => (vec![0, 1, 8, 16, 24, 0xFF], Vec::new()),
            AluOp::SatPkU8I16 => (vec![0, 8, 16, 0xFF], Vec::new()),
            AluOp::Med3 => (
                vec![ABS_MASK, INF_BITS, SIGN_BIT, CANONICAL_QNAN],
                Vec::new(),
            ),
            AluOp::Logic3(Logic3Op::LshlOr) | AluOp::Bfm => (vec![SHIFT_MASK], Vec::new()),
            AluOp::FindBitMsb { .. } => (vec![31, u32::MAX], Vec::new()),
            AluOp::Perm => (vec![0xFF, 0x7F, 1, 2, 3, 4, 8, 12, 13, 16, 24], Vec::new()),
            AluOp::Align64 { byte: false } => (vec![SHIFT_MASK], Vec::new()),
            AluOp::Align64 { byte: true } => (vec![3, 8], Vec::new()),
            AluOp::F16ToF32 => (MIX_U32S.to_vec(), vec![MIX_SUBNORMAL_SCALE]),
            AluOp::F32ToF16 { pack, .. } => {
                let mut u32s = vec![
                    16,
                    0x8000,
                    ABS_MASK,
                    INF_BITS,
                    0x4780_0000,
                    0x7C00,
                    0x7BFF,
                    0x7E00,
                    0x03FF,
                    13,
                    0x3880_0000,
                    0x3800_0000,
                    0x0FFF,
                    23,
                    0x7F_FFFF,
                    0x80_0000,
                    102,
                    112,
                    126,
                    0x3300_0000,
                ];
                if !pack {
                    u32s.push(0xFFFF_0000);
                }
                (u32s, Vec::new())
            }
            AluOp::PackF16 => (vec![0xFFFF, 16, 0x8000, 0x7FFF], Vec::new()),
            AluOp::CvtPkU8F32 => (vec![3, 0xFF], vec![0.0f32.to_bits(), 255.0f32.to_bits()]),
            AluOp::Ldexp => (
                vec![
                    ABS_MASK,
                    SIGN_BIT,
                    INF_BITS,
                    0x0080_0000,
                    0x007F_FFFF,
                    0x80_0000,
                    1,
                    23,
                    24,
                    149,
                    127,
                    128,
                    (-126i32) as u32,
                    (-150i32) as u32,
                    (-300i32) as u32,
                    300,
                ],
                Vec::new(),
            ),
            AluOp::Frexp { .. } => (
                vec![
                    ABS_MASK,
                    SIGN_BIT,
                    INF_BITS,
                    0x0080_0000,
                    0x807F_FFFF,
                    0x3F00_0000,
                    0x007F_FFFF,
                    23,
                    126,
                    148,
                ],
                Vec::new(),
            ),
            AluOp::CvtRoundI32 { half_up } => {
                let mut f32s = [0.0, TO_I32.low, TO_I32.high, TO_I32.limit]
                    .iter()
                    .map(|value: &f32| value.to_bits())
                    .collect::<Vec<_>>();
                if half_up {
                    f32s.push(0.5f32.to_bits());
                    f32s.push(1.0f32.to_bits());
                }
                (vec![TO_I32.max], f32s)
            }
            AluOp::LshlConstAdd(k) => (vec![k, 32 - k], Vec::new()),
            AluOp::PackB16(super::emit_stage::PackB16::Ll) => (vec![0xFFFF, 16], Vec::new()),
            AluOp::PackB16(super::emit_stage::PackB16::Lh) => {
                (vec![0xFFFF, 0xFFFF_0000], Vec::new())
            }
            AluOp::PackB16(super::emit_stage::PackB16::Hh) => (vec![16, 0xFFFF_0000], Vec::new()),
            AluOp::Sext(shift) => (vec![shift], Vec::new()),
            AluOp::QuadMask32 => (
                vec![1, 2, 3, 6, 12, 0xFF, 0x1111_1111, 0x0303_0303, 0x000F_000F],
                Vec::new(),
            ),
            AluOp::Cube(CubeOp::Ma) => (Vec::new(), vec![2.0f32.to_bits()]),
            AluOp::Cube(CubeOp::Id) => (
                Vec::new(),
                [0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0]
                    .into_iter()
                    .map(f32::to_bits)
                    .collect(),
            ),
            AluOp::Cube(CubeOp::Sc | CubeOp::Tc) => (Vec::new(), vec![0.0f32.to_bits()]),
            AluOp::Core(_)
            | AluOp::Ext(_)
            | AluOp::WithCarry(_)
            | AluOp::ExtPair(_)
            | AluOp::Med3Int { .. }
            | AluOp::Add3
            | AluOp::Logic3(_)
            | AluOp::LogicNeg(_)
            | AluOp::MulHi { .. }
            | AluOp::Bfi
            | AluOp::BcntAdd
            | AluOp::AbsDiffI32
            | AluOp::Bcnt0
            | AluOp::Ff0 => (Vec::new(), Vec::new()),
        }
    }

    /// 64-bit integer constants needed by `MulHi` and `Align64`.
    pub(super) fn u64_constants(self) -> &'static [u64] {
        match self {
            AluOp::MulHi { .. } | AluOp::MulHi24 { .. } | AluOp::Align64 { .. } => &[32],
            _ => &[],
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct AluSpec {
    pub(super) op: AluOp,
    pub(super) args: &'static [Ty],
    pub(super) result: Ty,
    /// Swap the first two operands (the `v_subrev`/`v_lshlrev` family).
    pub(super) reverse: bool,
}

const U: Ty = Ty::U32;
const F: Ty = Ty::F32;

/// How a plain ALU opcode lowers, or `None` when it is not in this slice.
pub(super) fn alu_spec(name: &str) -> Option<AluSpec> {
    let spec = |op, args: &'static [Ty], result, reverse| {
        Some(AluSpec {
            op,
            args,
            result,
            reverse,
        })
    };
    let core = |code, args: &'static [Ty], result| spec(AluOp::Core(code), args, result, false);
    let ext = |code, args: &'static [Ty], result| spec(AluOp::Ext(code), args, result, false);
    match name {
        // Float arithmetic.
        "v_add_f32" => core(129, &[F, F], F),
        "v_sub_f32" => core(131, &[F, F], F),
        "v_subrev_f32" => spec(AluOp::Core(131), &[F, F], F, true),
        // `v_mul_legacy_f32` flushes denormals on hardware; `v_mul_f32` is
        // the non-legacy multiply and stays a plain `OpFMul`.
        "v_mul_f32" => core(133, &[F, F], F),
        "v_mul_legacy_f32" => spec(AluOp::LegacyMul, &[F, F], F, false),
        "v_div_f32" => core(136, &[F, F], F),
        // GLSL.std.450: FAbs=4, SAbs=5, Sin=13, Cos=14, Exp=27, Log=28,
        // Sqrt=31, InverseSqrt=32, UMin=38, SMin=39, UMax=41, SMax=42,
        // Fma=50, NMin=79, NMax=80.
        // RDNA2 `v_min_f32`/`v_max_f32`/`v_min3_f32`/`v_max3_f32` implement
        // IEEE 754-2008 minNum/maxNum (return the non-NaN operand when one
        // input is NaN), which matches GLSL `NMin`/`NMax`, not `FMin`/`FMax`.
        "v_min_f32" => ext(79, &[F, F], F),
        "v_max_f32" => ext(80, &[F, F], F),
        "v_min_i32" => ext(39, &[U, U], U),
        "v_max_i32" => ext(42, &[U, U], U),
        "v_min_u32" => ext(38, &[U, U], U),
        "v_max_u32" => ext(41, &[U, U], U),
        "v_sqrt_f32" => ext(31, &[F], F),
        "v_rsqrt_f32" | "v_rsq_f32" => ext(32, &[F], F),
        // The console's exp/log are base 2; GLSL Exp/Log are base e.
        "v_exp_f32" => ext(29, &[F], F),
        "v_log_f32" => ext(30, &[F], F),
        // The console's sin/cos take revolutions; GLSL Sin/Cos take radians.
        "v_sin_f32" => spec(AluOp::Revolutions(13), &[F], F, false),
        "v_cos_f32" => spec(AluOp::Revolutions(14), &[F], F, false),
        "v_floor_f32" => ext(8, &[F], F),
        "v_ceil_f32" => ext(9, &[F], F),
        "v_trunc_f32" => ext(3, &[F], F),
        "v_rndne_f32" => ext(2, &[F], F),
        "v_fract_f32" => ext(10, &[F], F),
        // `v_mad_f32`/`v_madmk_f32`/`v_madak_f32` are the unfused legacy multiply-adds;
        // `Fma` rounds once and belongs to `v_fma_f32`, `v_fmaak_f32`, and `v_fmamk_f32`.
        "v_fma_f32" | "v_fmaak_f32" | "v_fmamk_f32" => ext(50, &[F, F, F], F),
        "v_min3_f32" => spec(AluOp::ExtPair(79), &[F, F, F], F, false),
        "v_max3_f32" => spec(AluOp::ExtPair(80), &[F, F, F], F, false),
        "v_min3_i32" => spec(AluOp::ExtPair(39), &[U, U, U], U, false),
        "v_max3_i32" => spec(AluOp::ExtPair(42), &[U, U, U], U, false),
        "v_min3_u32" => spec(AluOp::ExtPair(38), &[U, U, U], U, false),
        "v_max3_u32" => spec(AluOp::ExtPair(41), &[U, U, U], U, false),
        "v_med3_f32" => spec(AluOp::Med3, &[F, F, F], F, false),
        "v_med3_i32" => spec(AluOp::Med3Int { signed: true }, &[U, U, U], U, false),
        "v_med3_u32" => spec(AluOp::Med3Int { signed: false }, &[U, U, U], U, false),
        "v_mad_f32" | "v_madmk_f32" | "v_madak_f32" => {
            spec(AluOp::UnfusedMad, &[F, F, F], F, false)
        }
        "v_fma_legacy_f32" => spec(AluOp::LegacyFma, &[F, F, F], F, false),
        "v_rcp_f32" | "v_rcp_iflag_f32" => spec(AluOp::Recip, &[F], F, false),
        "v_cubeid_f32" => spec(AluOp::Cube(CubeOp::Id), &[F, F, F], F, false),
        "v_cubesc_f32" => spec(AluOp::Cube(CubeOp::Sc), &[F, F, F], F, false),
        "v_cubetc_f32" => spec(AluOp::Cube(CubeOp::Tc), &[F, F, F], F, false),
        "v_cubema_f32" => spec(AluOp::Cube(CubeOp::Ma), &[F, F, F], F, false),
        // Conversions & float exponent/half helpers.
        "v_cvt_f32_u32" => core(112, &[U], F),
        "v_cvt_f32_i32" => core(111, &[U], F),
        "v_cvt_u32_f32" => spec(AluOp::Saturate(TO_U32), &[F], U, false),
        "v_cvt_i32_f32" => spec(AluOp::Saturate(TO_I32), &[F], U, false),
        "v_cvt_flr_i32_f32" => spec(AluOp::CvtRoundI32 { half_up: false }, &[F], U, false),
        "v_cvt_rpi_i32_f32" => spec(AluOp::CvtRoundI32 { half_up: true }, &[F], U, false),
        "v_cvt_f32_f16" => spec(AluOp::F16ToF32, &[U], F, false),
        "v_cvt_f16_f32" => spec(
            AluOp::F32ToF16 {
                rtz: false,
                pack: false,
            },
            &[F],
            U,
            false,
        ),
        "v_cvt_pkrtz_f16_f32" => spec(
            AluOp::F32ToF16 {
                rtz: true,
                pack: true,
            },
            &[F, F],
            U,
            false,
        ),
        "v_pack_b32_f16" => spec(AluOp::PackF16, &[U, U], U, false),
        "v_cvt_pk_u8_f32" => spec(AluOp::CvtPkU8F32, &[F, U, U], U, false),
        "v_ldexp_f32" => spec(AluOp::Ldexp, &[F, U], F, false),
        "v_frexp_mant_f32" => spec(AluOp::Frexp { exp: false }, &[F], F, false),
        "v_frexp_exp_i32_f32" => spec(AluOp::Frexp { exp: true }, &[F], U, false),
        // The ubyte forms extract a byte of the dword and convert it as an
        // unsigned value (VOP1 0x11..0x14).
        "v_cvt_f32_ubyte0" => spec(AluOp::Byte(0), &[U], F, false),
        "v_cvt_f32_ubyte1" => spec(AluOp::Byte(8), &[U], F, false),
        "v_cvt_f32_ubyte2" => spec(AluOp::Byte(16), &[U], F, false),
        "v_cvt_f32_ubyte3" => spec(AluOp::Byte(24), &[U], F, false),
        // Integer & bit arithmetic (vector).
        "v_add_u32" | "v_add_i32" | "v_add_nc_u32" | "v_add_nc_i32" => core(128, &[U, U], U),
        "v_add3_u32" => spec(AluOp::Add3, &[U, U, U], U, false),
        "v_sub_u32" | "v_sub_i32" | "v_sub_nc_u32" | "v_sub_nc_i32" => core(130, &[U, U], U),
        "v_subrev_u32" | "v_subrev_nc_u32" => spec(AluOp::Core(130), &[U, U], U, true),
        "v_mul_lo_u32" | "v_mul_lo_i32" => core(132, &[U, U], U),
        "v_mul_hi_u32" => spec(AluOp::MulHi { signed: false }, &[U, U], U, false),
        "v_mul_hi_i32" => spec(AluOp::MulHi { signed: true }, &[U, U], U, false),
        "v_mul_u32_u24" => spec(
            AluOp::MulMad24 {
                signed: false,
                mad: false,
            },
            &[U, U],
            U,
            false,
        ),
        "v_mul_i32_i24" => spec(
            AluOp::MulMad24 {
                signed: true,
                mad: false,
            },
            &[U, U],
            U,
            false,
        ),
        "v_mul_hi_u32_u24" => spec(AluOp::MulHi24 { signed: false }, &[U, U], U, false),
        "v_mul_hi_i32_i24" => spec(AluOp::MulHi24 { signed: true }, &[U, U], U, false),
        "v_sad_u8" => spec(
            AluOp::Sad(super::emit_stage::SadOp::U8),
            &[U, U, U],
            U,
            false,
        ),
        "v_sad_hi_u8" => spec(
            AluOp::Sad(super::emit_stage::SadOp::HiU8),
            &[U, U, U],
            U,
            false,
        ),
        "v_sad_u16" => spec(
            AluOp::Sad(super::emit_stage::SadOp::U16),
            &[U, U, U],
            U,
            false,
        ),
        "v_sad_u32" => spec(
            AluOp::Sad(super::emit_stage::SadOp::U32),
            &[U, U, U],
            U,
            false,
        ),
        "v_msad_u8" => spec(
            AluOp::Sad(super::emit_stage::SadOp::MsadU8),
            &[U, U, U],
            U,
            false,
        ),
        "v_lerp_u8" => spec(AluOp::LerpU8, &[U, U, U], U, false),
        "v_sat_pk_u8_i16" => spec(AluOp::SatPkU8I16, &[U], U, false),
        "v_mad_u32_u24" => spec(
            AluOp::MulMad24 {
                signed: false,
                mad: true,
            },
            &[U, U, U],
            U,
            false,
        ),
        "v_mad_i32_i24" => spec(
            AluOp::MulMad24 {
                signed: true,
                mad: true,
            },
            &[U, U, U],
            U,
            false,
        ),
        "v_bfe_u32" => spec(
            AluOp::BitField {
                signed: false,
                scalar: false,
            },
            &[U, U, U],
            U,
            false,
        ),
        "v_bfe_i32" => spec(
            AluOp::BitField {
                signed: true,
                scalar: false,
            },
            &[U, U, U],
            U,
            false,
        ),
        "v_bfi_b32" => spec(AluOp::Bfi, &[U, U, U], U, false),
        "v_bfrev_b32" => core(204, &[U], U),
        "v_bcnt_u32_b32" => spec(AluOp::BcntAdd, &[U, U], U, false),
        "v_ffbh_u32" => spec(AluOp::FindBitMsb { signed: false }, &[U], U, false),
        "v_ffbl_b32" => ext(73, &[U], U),
        "v_ffbh_i32" => spec(AluOp::FindBitMsb { signed: true }, &[U], U, false),
        "v_perm_b32" => spec(AluOp::Perm, &[U, U, U], U, false),
        "v_alignbit_b32" => spec(AluOp::Align64 { byte: false }, &[U, U, U], U, false),
        "v_alignbyte_b32" => spec(AluOp::Align64 { byte: true }, &[U, U, U], U, false),
        "v_lshl_add_u32" => spec(AluOp::LshlAdd, &[U, U, U], U, false),
        "v_add_lshl_u32" => spec(AluOp::AddLshl, &[U, U, U], U, false),
        "v_and_or_b32" => spec(AluOp::Logic3(Logic3Op::AndOr), &[U, U, U], U, false),
        "v_or3_b32" => spec(AluOp::Logic3(Logic3Op::Or3), &[U, U, U], U, false),
        "v_xor3_b32" => spec(AluOp::Logic3(Logic3Op::Xor3), &[U, U, U], U, false),
        "v_lshl_or_b32" => spec(AluOp::Logic3(Logic3Op::LshlOr), &[U, U, U], U, false),
        "v_xad_u32" => spec(AluOp::Logic3(Logic3Op::Xad), &[U, U, U], U, false),
        "v_and_b32" => core(199, &[U, U], U),
        "v_or_b32" => core(197, &[U, U], U),
        "v_xor_b32" => core(198, &[U, U], U),
        "v_not_b32" => core(200, &[U], U),
        // OpShiftLeftLogical=196, OpShiftRightLogical=194,
        // OpShiftRightArithmetic=195; the `rev` forms take the amount first.
        "v_lshlrev_b32" => spec(AluOp::Shift(196), &[U, U], U, true),
        "v_lshrrev_b32" => spec(AluOp::Shift(194), &[U, U], U, true),
        "v_ashrrev_i32" => spec(AluOp::Shift(195), &[U, U], U, true),
        // Scalar (wave-uniform) 32-bit arithmetic.
        "s_add_i32" | "s_add_u32" => core(128, &[U, U], U),
        "s_sub_i32" | "s_sub_u32" => core(130, &[U, U], U),
        "s_addc_u32" => spec(AluOp::WithCarry(128), &[U, U], U, false),
        "s_subb_u32" => spec(AluOp::WithCarry(130), &[U, U], U, false),
        "s_mul_i32" => core(132, &[U, U], U),
        "s_mul_hi_u32" => spec(AluOp::MulHi { signed: false }, &[U, U], U, false),
        "s_mul_hi_i32" => spec(AluOp::MulHi { signed: true }, &[U, U], U, false),
        "s_and_b32" => core(199, &[U, U], U),
        "s_or_b32" => core(197, &[U, U], U),
        "s_xor_b32" => core(198, &[U, U], U),
        "s_not_b32" => core(200, &[U], U),
        "s_andn2_b32" => spec(AluOp::LogicNeg(LogicNegOp::AndN2), &[U, U], U, false),
        "s_orn2_b32" => spec(AluOp::LogicNeg(LogicNegOp::OrN2), &[U, U], U, false),
        "s_nand_b32" => spec(AluOp::LogicNeg(LogicNegOp::Nand), &[U, U], U, false),
        "s_nor_b32" => spec(AluOp::LogicNeg(LogicNegOp::Nor), &[U, U], U, false),
        "s_xnor_b32" | "v_xnor_b32" => spec(AluOp::LogicNeg(LogicNegOp::Xnor), &[U, U], U, false),
        "s_lshl_b32" => spec(AluOp::Shift(196), &[U, U], U, false),
        "s_lshr_b32" => spec(AluOp::Shift(194), &[U, U], U, false),
        "s_ashr_i32" => spec(AluOp::Shift(195), &[U, U], U, false),
        "s_lshl1_add_u32" => spec(AluOp::LshlConstAdd(1), &[U, U], U, false),
        "s_lshl2_add_u32" => spec(AluOp::LshlConstAdd(2), &[U, U], U, false),
        "s_lshl3_add_u32" => spec(AluOp::LshlConstAdd(3), &[U, U], U, false),
        "s_lshl4_add_u32" => spec(AluOp::LshlConstAdd(4), &[U, U], U, false),
        "s_abs_i32" => ext(5, &[U], U),
        "s_min_i32" => ext(39, &[U, U], U),
        "s_max_i32" => ext(42, &[U, U], U),
        "s_min_u32" => ext(38, &[U, U], U),
        "s_max_u32" => ext(41, &[U, U], U),
        "s_bfe_u32" => spec(
            AluOp::BitField {
                signed: false,
                scalar: true,
            },
            &[U, U],
            U,
            false,
        ),
        "s_bfe_i32" => spec(
            AluOp::BitField {
                signed: true,
                scalar: true,
            },
            &[U, U],
            U,
            false,
        ),
        "s_bfm_b32" | "v_bfm_b32" => spec(AluOp::Bfm, &[U, U], U, false),
        "s_brev_b32" => core(204, &[U], U),
        "s_bcnt0_i32_b32" => spec(AluOp::Bcnt0, &[U], U, false),
        "s_bcnt1_i32_b32" => core(205, &[U], U),
        "s_ff0_i32_b32" => spec(AluOp::Ff0, &[U], U, false),
        "s_flbit_i32_b32" => spec(AluOp::FindBitMsb { signed: false }, &[U], U, false),
        "s_flbit_i32" => spec(AluOp::FindBitMsb { signed: true }, &[U], U, false),
        "s_ff1_i32_b32" => ext(73, &[U], U),
        "s_sext_i32_i8" => spec(AluOp::Sext(24), &[U], U, false),
        "s_sext_i32_i16" => spec(AluOp::Sext(16), &[U], U, false),
        "s_absdiff_i32" => spec(AluOp::AbsDiffI32, &[U, U], U, false),
        "s_pack_ll_b32_b16" => spec(
            AluOp::PackB16(super::emit_stage::PackB16::Ll),
            &[U, U],
            U,
            false,
        ),
        "s_pack_lh_b32_b16" => spec(
            AluOp::PackB16(super::emit_stage::PackB16::Lh),
            &[U, U],
            U,
            false,
        ),
        "s_pack_hh_b32_b16" => spec(
            AluOp::PackB16(super::emit_stage::PackB16::Hh),
            &[U, U],
            U,
            false,
        ),
        "s_quadmask_b32" => spec(AluOp::QuadMask32, &[U], U, false),
        _ => return None,
    }
}

/// Bootstrap pass for `mask_high_values`: runs the full phi fixpoint loop
/// with `mask_high` fixed empty so `mask_high_values` and canonical
/// `value_types` stay acyclic.
pub(super) fn value_types_raw(
    program: &Program,
    defined_inputs: &std::collections::HashSet<Value>,
    is_graphics: bool,
) -> HashMap<Value, Ty> {
    value_types(
        program,
        defined_inputs,
        is_graphics,
        &std::collections::HashSet::new(),
    )
}

/// The type each IR value carries, through moves and phis. The machine's
/// dwords are untyped; the opcode and the data flow decide.
///
/// `defined_inputs` lists program inputs bound externally (push-constant SGPRs,
/// `GroupId`, `ThreadIdInGroup`); those keep `Ty::U32`.
pub(super) fn value_types(
    program: &Program,
    defined_inputs: &std::collections::HashSet<Value>,
    is_graphics: bool,
    mask_high: &std::collections::HashSet<Value>,
) -> HashMap<Value, Ty> {
    let mut types: HashMap<Value, Ty> = HashMap::new();
    for (reg, value) in &program.inputs {
        // EXEC enters true; SCC is always a scalar boolean flag; unbound VCC
        // enters as an undefined boolean per invocation; externally bound
        // inputs and VGPRs enter as untyped dwords.
        let unbound_mask = !defined_inputs.contains(value)
            && (*reg == Reg::S(crate::ir::VCC)
                || (program.wave64 && *reg == Reg::S(crate::ir::VCC + 1)));
        types.insert(
            *value,
            if is_exec_reg(*reg) || *reg == Reg::Scc || unbound_mask {
                Ty::Bool
            } else {
                Ty::U32
            },
        );
    }
    for block in &program.blocks {
        for inst in &block.insts {
            for (_, value) in &inst.writes {
                types.insert(*value, Ty::U32);
            }
        }
        for phi in &block.phis {
            let t = [Ty::U32, Ty::Bool][usize::from(is_exec_reg(phi.reg))];
            types.insert(phi.value, t);
        }
    }
    let empty_promoted = HashSet::new();
    converge_forward_types(program, &mut types, is_graphics, mask_high, &empty_promoted);
    promote_mask_phis(program, &mut types, is_graphics, mask_high);
    types
}

fn converge_forward_types(
    program: &Program,
    types: &mut HashMap<Value, Ty>,
    is_graphics: bool,
    mask_high: &HashSet<Value>,
    pinned_bool: &HashSet<Value>,
) {
    let mut changed = true;
    while changed {
        changed = false;
        for block in &program.blocks {
            for inst in &block.insts {
                let name = inst.name();
                for (reg, value) in &inst.writes {
                    if pinned_bool.contains(value) {
                        continue;
                    }
                    let ty = result_type(
                        name,
                        inst,
                        *reg,
                        types,
                        is_graphics,
                        program.wave64,
                        mask_high,
                    );
                    if types.get(value) != Some(&ty) {
                        types.insert(*value, ty);
                        changed = true;
                    }
                }
            }
            for phi in &block.phis {
                if is_exec_reg(phi.reg) || pinned_bool.contains(&phi.value) {
                    continue;
                }
                let ty = phi_type(phi, types);
                if types.get(&phi.value) != Some(&ty) {
                    types.insert(phi.value, ty);
                    changed = true;
                }
            }
        }
    }
}

fn is_lane_mask_sop(name: &str, wave64: bool) -> Option<u8> {
    match name {
        "s_mov_b64" | "s_not_b64" | "s_wqm_b64" => Some(1),
        "s_and_b64" | "s_or_b64" | "s_xor_b64" | "s_andn2_b64" | "s_orn2_b64" | "s_nand_b64"
        | "s_nor_b64" | "s_xnor_b64" | "s_cselect_b64" => Some(2),
        "s_mov_b32" | "s_not_b32" | "s_wqm_b32" if !wave64 => Some(1),
        "s_and_b32" | "s_or_b32" | "s_xor_b32" | "s_andn2_b32" | "s_orn2_b32" | "s_nand_b32"
        | "s_nor_b32" | "s_xnor_b32" | "s_cselect_b32"
            if !wave64 =>
        {
            Some(2)
        }
        _ => None,
    }
}

/// Promote ordinary-SGPR `Ty::U32` phis (such as loop break masks initialized
/// with `s_mov_b64`/`s_mov_b32` `0` or `-1`) to `Ty::Bool` when every
/// transitive consumer uses the value solely as a per-lane boolean mask and at
/// least one `Ty::Bool` value flows into the phi chain.
fn promote_mask_phis(
    program: &Program,
    types: &mut HashMap<Value, Ty>,
    is_graphics: bool,
    mask_high: &HashSet<Value>,
) {
    let ty_of = |types: &HashMap<Value, Ty>, v: Value| types.get(&v).copied().unwrap_or(Ty::U32);
    let mut cand_lo: HashSet<Value> = HashSet::new();
    let mut cand_pairs: HashMap<Value, Value> = HashMap::new();
    let mut pair_lo_of_hi: HashMap<Value, Value> = HashMap::new();

    for block in &program.blocks {
        for phi in &block.phis {
            let Reg::S(code) = phi.reg else {
                continue;
            };
            if (code >= crate::ir::VCC && !is_vcc_reg(phi.reg))
                || ty_of(types, phi.value) != Ty::U32
                || phi.args.is_empty()
            {
                continue;
            }
            let all_bool_or_u32 = phi
                .args
                .iter()
                .all(|&a| a == phi.value || matches!(ty_of(types, a), Ty::Bool | Ty::U32));
            if !all_bool_or_u32 {
                continue;
            }
            if program.wave64 {
                if code % 2 != 0 || code > crate::ir::VCC {
                    continue;
                }
                let Some(phi_hi) = block.phis.iter().find(|p| p.reg == Reg::S(code + 1)) else {
                    continue;
                };
                if phi_hi.args.len() != phi.args.len() {
                    continue;
                }
                let hi_ty = ty_of(types, phi_hi.value);
                if hi_ty != Ty::U32 && !(hi_ty == Ty::Bool && mask_high.contains(&phi_hi.value)) {
                    continue;
                }
                let edges_match = phi.args.iter().zip(&phi_hi.args).all(|(&a_lo, &a_hi)| {
                    if a_lo == phi.value && a_hi == phi_hi.value {
                        return true;
                    }
                    if a_lo == phi.value || a_hi == phi_hi.value {
                        return false;
                    }
                    let lo_t = ty_of(types, a_lo);
                    let hi_t = ty_of(types, a_hi);
                    matches!(lo_t, Ty::Bool | Ty::U32)
                        && matches!(hi_t, Ty::Bool | Ty::U32)
                        && (lo_t == Ty::Bool) == (hi_t == Ty::Bool)
                });
                if !edges_match {
                    continue;
                }
                cand_lo.insert(phi.value);
                cand_pairs.insert(phi.value, phi_hi.value);
                pair_lo_of_hi.insert(phi_hi.value, phi.value);
            } else if code != crate::ir::VCC + 1 && !mask_high.contains(&phi.value) {
                cand_lo.insert(phi.value);
            }
        }
    }
    let const_u32 =
        super::exec::collect_const_u32(program, super::exec::program_uses_exec(program));
    let sgpr_const_32 = |inst: &Inst, operand: &Operand| -> Option<u32> {
        inline_bits(operand).or_else(|| match *operand {
            Operand::Literal(bits) => Some(bits),
            Operand::Scalar { code: 125, .. } => Some(0),
            Operand::Scalar { code, .. }
                if !is_exec_reg(Reg::S(code))
                    && !is_vcc_reg(Reg::S(code))
                    && code != crate::ir::M0 =>
            {
                inst.read(Reg::S(code))
                    .and_then(|v| const_u32.get(&v).copied())
            }
            _ => None,
        })
    };
    let sgpr_const_64 = |inst: &Inst, operand: &Operand| -> Option<(u32, u32)> {
        super::wide::inline_int64(operand).or_else(|| match *operand {
            Operand::Literal(bits) => Some((bits, 0)),
            Operand::Scalar { code: 125, .. } => Some((0, 0)),
            Operand::Scalar { code, dwords: 2 }
                if code % 2 == 0 && !is_exec_reg(Reg::S(code)) && !is_vcc_reg(Reg::S(code)) =>
            {
                let lo = inst
                    .read(Reg::S(code))
                    .and_then(|v| const_u32.get(&v).copied());
                let hi = code
                    .checked_add(1)
                    .and_then(|c| inst.read(Reg::S(c)))
                    .and_then(|v| const_u32.get(&v).copied());
                lo.zip(hi)
            }
            _ => None,
        })
    };
    let is_fold_const_pair = |inst: &Inst, op: &Operand| -> bool {
        sgpr_const_64(inst, op).is_some_and(|(lo, hi)| {
            if program.wave64 {
                (lo == 0 && hi == 0) || (lo == u32::MAX && hi == u32::MAX)
            } else {
                lo == 0 || lo == u32::MAX
            }
        })
    };
    let is_cmp_u64_fold_const = |inst: &Inst, op: &Operand| -> bool {
        sgpr_const_64(inst, op)
            .is_some_and(|(lo, hi)| (lo == 0 && hi == 0) || (lo == u32::MAX && hi == u32::MAX))
    };
    let is_fold_const_dword = |inst: &Inst, op: &Operand| -> bool {
        sgpr_const_32(inst, op).is_some_and(|bits| bits == 0 || bits == u32::MAX)
    };

    let mut sop_lo: HashSet<Value> = HashSet::new();
    let mut sgpr_cselect_lo: HashSet<Value> = HashSet::new();
    let mut sgpr_cselect_pairs: HashMap<Value, Value> = HashMap::new();
    let mut sop_pairs: HashMap<Value, Value> = HashMap::new();
    let mut sop_lo_of_hi: HashMap<Value, Value> = HashMap::new();
    let mut w32_b64_hi: HashMap<Value, Value> = HashMap::new();
    for block in &program.blocks {
        for inst in &block.insts {
            let Some(arity) = is_lane_mask_sop(inst.name(), program.wave64) else {
                continue;
            };
            let writes: Vec<(Reg, Value)> = inst
                .writes
                .iter()
                .copied()
                .filter(|(reg, _)| *reg != Reg::Scc)
                .collect();
            let has_sgpr_cselect_arm = match inst.name() {
                "s_cselect_b64" => operands(inst).iter().take(2).any(|op| {
                    !matches!(op, Operand::Const(128 | 193)) && is_fold_const_pair(inst, op)
                }),
                "s_cselect_b32" if !program.wave64 => operands(inst).iter().take(2).any(|op| {
                    !matches!(op, Operand::Const(128 | 193)) && is_fold_const_dword(inst, op)
                }),
                _ => false,
            };
            if program.wave64 {
                if let [(Reg::S(d_lo), v_lo), (Reg::S(d_hi), v_hi)] = writes.as_slice()
                    && *d_lo <= crate::ir::VCC
                    && *d_lo % 2 == 0
                    && *d_hi == d_lo + 1
                    && ty_of(types, *v_lo) == Ty::U32
                    && (ty_of(types, *v_hi) == Ty::U32 || mask_high.contains(v_hi))
                {
                    sop_lo.insert(*v_lo);
                    sop_pairs.insert(*v_lo, *v_hi);
                    sop_lo_of_hi.insert(*v_hi, *v_lo);
                    if has_sgpr_cselect_arm {
                        sgpr_cselect_lo.insert(*v_lo);
                        sgpr_cselect_pairs.insert(*v_lo, *v_hi);
                    }
                }
            } else if inst.name().ends_with("_b32") {
                if let [(Reg::S(dst), v)] = writes.as_slice()
                    && *dst <= crate::ir::VCC
                    && ty_of(types, *v) == Ty::U32
                    && !mask_high.contains(v)
                {
                    sop_lo.insert(*v);
                    if has_sgpr_cselect_arm {
                        sgpr_cselect_lo.insert(*v);
                    }
                }
            } else if let [(Reg::S(d_lo), v_lo), (Reg::S(d_hi), v_hi)] = writes.as_slice()
                && *d_lo <= crate::ir::VCC
                && *d_lo % 2 == 0
                && *d_hi == d_lo + 1
                && ty_of(types, *v_lo) == Ty::U32
                && !mask_high.contains(v_lo)
            {
                sop_lo.insert(*v_lo);
                if has_sgpr_cselect_arm {
                    sgpr_cselect_lo.insert(*v_lo);
                }
                let has_scalar_src = operands(inst)
                    .iter()
                    .take(usize::from(arity))
                    .any(|op| matches!(op, Operand::Scalar { .. }));
                if has_scalar_src {
                    w32_b64_hi.insert(*v_hi, *v_lo);
                }
            }
        }
    }
    if cand_lo.is_empty() && sgpr_cselect_lo.is_empty() {
        return;
    }
    if !program.wave64 && !w32_b64_hi.is_empty() {
        let mut phi_hi_changed = true;
        while phi_hi_changed {
            phi_hi_changed = false;
            for block in &program.blocks {
                for phi_hi in &block.phis {
                    let Reg::S(code_hi) = phi_hi.reg else {
                        continue;
                    };
                    if code_hi % 2 != 1
                        || (code_hi >= crate::ir::VCC && code_hi != crate::ir::VCC + 1)
                        || w32_b64_hi.contains_key(&phi_hi.value)
                    {
                        continue;
                    }
                    let Some(phi_lo) = block.phis.iter().find(|p| p.reg == Reg::S(code_hi - 1))
                    else {
                        continue;
                    };
                    if !cand_lo.contains(&phi_lo.value) || phi_hi.args.len() != phi_lo.args.len() {
                        continue;
                    }
                    if phi_hi
                        .args
                        .iter()
                        .any(|&arg| arg != phi_hi.value && w32_b64_hi.contains_key(&arg))
                    {
                        w32_b64_hi.insert(phi_hi.value, phi_lo.value);
                        phi_hi_changed = true;
                    }
                }
            }
        }
    }

    let lo_of = |v: Value, cand_lo: &HashSet<Value>, sop_lo: &HashSet<Value>| -> Option<Value> {
        if cand_lo.contains(&v) || sop_lo.contains(&v) {
            return Some(v);
        }
        if program.wave64 {
            pair_lo_of_hi
                .get(&v)
                .or_else(|| sop_lo_of_hi.get(&v))
                .copied()
                .filter(|lo| cand_lo.contains(lo) || sop_lo.contains(lo))
        } else {
            None
        }
    };
    let hi_of = |v_lo: Value| -> Option<Value> {
        cand_pairs
            .get(&v_lo)
            .or_else(|| sop_pairs.get(&v_lo))
            .copied()
    };
    let prune_val = |v_lo: Value,
                     cand_lo: &mut HashSet<Value>,
                     sop_lo: &mut HashSet<Value>|
     -> bool { cand_lo.remove(&v_lo) | sop_lo.remove(&v_lo) };

    let mut changed = true;
    while changed {
        changed = false;
        // `s_cselect_b64` / `s_cselect_b32` writing an ordinary SGPR (pair)
        // refuses `"mask operand mix"` if one operand is a mask and the other
        // is a non-0/-1 integer value; accept inline or SGPR-held 0/-1 arms.
        for block in &program.blocks {
            for inst in &block.insts {
                if inst.name() == "s_cselect_b64" {
                    let Some(&(Reg::S(dst_lo), dst_val)) =
                        inst.writes.iter().find(|(reg, _)| *reg != Reg::Scc)
                    else {
                        continue;
                    };
                    if dst_lo >= crate::ir::VCC || !sop_lo.contains(&dst_val) {
                        continue;
                    }
                    let sources = operands(inst);
                    let mask_capable = |op: &Operand| {
                        bool_pair(inst, op, types)
                            || is_fold_const_pair(inst, op)
                            || matches!(*op, Operand::Scalar { code, dwords: 2 }
                                if code % 2 == 0
                                    && inst.read(Reg::S(code)).is_some_and(|v| {
                                        cand_lo.contains(&v) || sop_lo.contains(&v)
                                    })
                                    && (!program.wave64
                                        || code.checked_add(1).and_then(|c| inst.read(Reg::S(c)))
                                            == inst.read(Reg::S(code)).and_then(&hi_of)))
                    };
                    if sources.len() < 2 || !mask_capable(&sources[0]) || !mask_capable(&sources[1])
                    {
                        changed |= sop_lo.remove(&dst_val);
                    }
                } else if !program.wave64 && inst.name() == "s_cselect_b32" {
                    let Some(&(Reg::S(dst), dst_val)) =
                        inst.writes.iter().find(|(reg, _)| *reg != Reg::Scc)
                    else {
                        continue;
                    };
                    if dst >= crate::ir::VCC || !sop_lo.contains(&dst_val) {
                        continue;
                    }
                    let sources = operands(inst);
                    let mask_capable = |op: &Operand| {
                        bool_dword(inst, op, types, mask_high)
                            || is_fold_const_dword(inst, op)
                            || matches!(*op, Operand::Scalar { code, dwords: 1 }
                            if inst.read(Reg::S(code)).is_some_and(|v| {
                                cand_lo.contains(&v) || sop_lo.contains(&v)
                            }))
                    };
                    if sources.len() < 2 || !mask_capable(&sources[0]) || !mask_capable(&sources[1])
                    {
                        changed |= sop_lo.remove(&dst_val);
                    }
                }
            }
        }

        // Check every `Phi` edge reading a candidate, SOP intermediate, or wave32
        // `_b64` high dword whose low half is tracked.
        for block in &program.blocks {
            for phi in &block.phis {
                let mut phi_bad_los: Vec<Value> = Vec::new();
                for (pos, &arg) in phi.args.iter().enumerate() {
                    if arg == phi.value {
                        continue;
                    }
                    if !program.wave64
                        && let Some(&hi_partner_lo) = w32_b64_hi.get(&arg)
                        && (cand_lo.contains(&hi_partner_lo) || sop_lo.contains(&hi_partner_lo))
                    {
                        let hi_phi_ok = (ty_of(types, phi.value) == Ty::Bool
                            && mask_high.contains(&phi.value))
                            || (matches!(phi.reg, Reg::S(c) if c % 2 == 1)
                                && block
                                    .phis
                                    .iter()
                                    .find(
                                        |p| matches!(phi.reg, Reg::S(c) if p.reg == Reg::S(c - 1)),
                                    )
                                    .is_some_and(|p_lo| {
                                        p_lo.args.get(pos).copied() == Some(hi_partner_lo)
                                            && w32_b64_hi.get(&phi.value) == Some(&p_lo.value)
                                            && (ty_of(types, p_lo.value) == Ty::Bool
                                                || cand_lo.contains(&p_lo.value))
                                    }));
                        if !hi_phi_ok {
                            phi_bad_los.push(hi_partner_lo);
                        }
                    }
                    let Some(v_lo) = lo_of(arg, &cand_lo, &sop_lo) else {
                        continue;
                    };
                    let ok = if !program.wave64 {
                        (ty_of(types, phi.value) == Ty::Bool
                            && (!mask_high.contains(&phi.value) || is_exec_reg(phi.reg)))
                            || cand_lo.contains(&phi.value)
                    } else if phi.reg == Reg::S(crate::ir::EXEC) {
                        arg == v_lo
                            && block
                                .phis
                                .iter()
                                .find(|p| p.reg == Reg::S(crate::ir::EXEC + 1))
                                .is_none_or(|p_hi| p_hi.args.get(pos).copied() == hi_of(v_lo))
                    } else if phi.reg == Reg::S(crate::ir::EXEC + 1) {
                        Some(arg) == hi_of(v_lo)
                            && block
                                .phis
                                .iter()
                                .find(|p| p.reg == Reg::S(crate::ir::EXEC))
                                .is_some_and(|p_lo| p_lo.args.get(pos).copied() == Some(v_lo))
                    } else if let Reg::S(c) = phi.reg
                        && (c < crate::ir::VCC || is_vcc_reg(phi.reg))
                    {
                        let base = c & !1;
                        let p_lo = block.phis.iter().find(|p| p.reg == Reg::S(base));
                        let p_hi = block.phis.iter().find(|p| p.reg == Reg::S(base + 1));
                        match (p_lo, p_hi) {
                            (Some(p_lo), Some(p_hi))
                                if p_lo.args.len() == p_hi.args.len()
                                    && p_lo.args.get(pos).copied() == Some(v_lo)
                                    && p_hi.args.get(pos).copied() == hi_of(v_lo) =>
                            {
                                (ty_of(types, p_lo.value) == Ty::Bool
                                    && ty_of(types, p_hi.value) == Ty::Bool)
                                    || cand_lo.contains(&p_lo.value)
                            }
                            _ => false,
                        }
                    } else {
                        false
                    };
                    if !ok {
                        phi_bad_los.push(v_lo);
                    }
                }
                for v_lo in phi_bad_los {
                    changed |= prune_val(v_lo, &mut cand_lo, &mut sop_lo);
                }
            }
        }

        // Check every instruction reading a candidate, SOP intermediate, or
        // wave32 `_b64` high dword whose low half is tracked.
        for block in &program.blocks {
            for inst in &block.insts {
                let tracked_reads: Vec<(Reg, Value, Value)> = inst
                    .reads
                    .iter()
                    .filter_map(|&(reg, val)| {
                        lo_of(val, &cand_lo, &sop_lo).map(|lo| (reg, val, lo))
                    })
                    .collect();
                let w32_hi_reads: Vec<(Reg, Value)> = if !program.wave64 {
                    inst.reads
                        .iter()
                        .filter_map(|&(reg, val)| {
                            w32_b64_hi
                                .get(&val)
                                .copied()
                                .filter(|lo| cand_lo.contains(lo) || sop_lo.contains(lo))
                                .map(|lo| (reg, lo))
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                if tracked_reads.is_empty() && w32_hi_reads.is_empty() {
                    continue;
                }
                let name = inst.name();
                let sources = operands(inst);
                let sop_dst_ok = || -> bool {
                    let non_scc: Vec<(Reg, Value)> = inst
                        .writes
                        .iter()
                        .copied()
                        .filter(|(reg, _)| *reg != Reg::Scc)
                        .collect();
                    !non_scc.is_empty()
                        && non_scc.iter().any(|&(reg, val)| {
                            is_exec_reg(reg)
                                || (ty_of(types, val) == Ty::Bool && !mask_high.contains(&val))
                                || sop_lo.contains(&val)
                        })
                };
                let operand_matches = |op: &Operand,
                                       expected_dwords: u8,
                                       reg: Reg,
                                       val: Value,
                                       v_lo: Value|
                 -> bool {
                    let Operand::Scalar { code, dwords } = *op else {
                        return false;
                    };
                    if dwords != expected_dwords {
                        return false;
                    }
                    if expected_dwords == 2 {
                        if code % 2 != 0 {
                            return false;
                        }
                        if program.wave64 {
                            (reg == Reg::S(code) || reg == Reg::S(code + 1))
                                && inst.read(Reg::S(code)) == Some(v_lo)
                                && inst.read(Reg::S(code + 1)) == hi_of(v_lo)
                        } else {
                            reg == Reg::S(code) && inst.read(Reg::S(code)) == Some(val)
                        }
                    } else {
                        !program.wave64
                            && reg == Reg::S(code)
                            && inst.read(Reg::S(code)) == Some(val)
                    }
                };
                let inst_ok = |reg: Reg, val: Value, v_lo: Value| -> bool {
                    if let Some(arity) = is_lane_mask_sop(name, program.wave64) {
                        let expected_dwords = if name.ends_with("_b64") { 2 } else { 1 };
                        let ops_ok = (0..usize::from(arity)).any(|idx| {
                            sources.get(idx).is_some_and(|op| {
                                operand_matches(op, expected_dwords, reg, val, v_lo)
                            })
                        });
                        return ops_ok && sop_dst_ok();
                    }
                    match name {
                        "s_andn1_wrexec_b64" | "s_andn2_wrexec_b64" => sources
                            .first()
                            .is_some_and(|op| operand_matches(op, 2, reg, val, v_lo)),
                        "s_andn1_wrexec_b32" | "s_andn2_wrexec_b32" => {
                            !program.wave64
                                && sources
                                    .first()
                                    .is_some_and(|op| operand_matches(op, 1, reg, val, v_lo))
                        }
                        name if super::exec::saveexec_op(name).is_some() => {
                            let is_b32 = super::exec::saveexec_op(name).is_some_and(|(_, b32)| b32);
                            if is_b32 {
                                !program.wave64
                                    && sources
                                        .first()
                                        .is_some_and(|op| operand_matches(op, 1, reg, val, v_lo))
                            } else {
                                sources
                                    .first()
                                    .is_some_and(|op| operand_matches(op, 2, reg, val, v_lo))
                            }
                        }
                        "s_cmp_eq_u64" | "s_cmp_lg_u64" => {
                            sources.len() >= 2
                                && (0..2).any(|idx| {
                                    operand_matches(&sources[idx], 2, reg, val, v_lo)
                                        && is_cmp_u64_fold_const(inst, &sources[1 - idx])
                                })
                        }
                        "s_cbranch_vccz" | "s_cbranch_vccnz" => is_vcc_reg(reg),
                        "v_cndmask_b32" | "v_add_co_ci_u32" | "v_sub_co_ci_u32"
                        | "v_subrev_co_ci_u32" => {
                            let expected_dwords = if program.wave64 { 2 } else { 1 };
                            let mask_ok = sources.get(2).is_some_and(|op| {
                                operand_matches(op, expected_dwords, reg, val, v_lo)
                            });
                            let data_reads_tracked = sources.iter().take(2).any(|op| match *op {
                                Operand::Scalar { code, dwords } => (0..dwords).any(|i| {
                                    code.checked_add(i)
                                        .and_then(|c| inst.read(Reg::S(c)))
                                        .is_some_and(|rv| {
                                            lo_of(rv, &cand_lo, &sop_lo) == Some(v_lo)
                                        })
                                }),
                                _ => false,
                            });
                            mask_ok && !data_reads_tracked
                        }
                        _ => false,
                    }
                };
                let w32_hi_ok = |reg: Reg, v_lo: Value| -> bool {
                    let pair_op_ok = |op: &Operand| -> bool {
                        matches!(*op, Operand::Scalar { code, dwords: 2 }
                            if code % 2 == 0
                                && reg == Reg::S(code + 1)
                                && inst.read(Reg::S(code)) == Some(v_lo))
                    };
                    if let Some(arity) = is_lane_mask_sop(name, program.wave64) {
                        return name.ends_with("_b64")
                            && (0..usize::from(arity))
                                .any(|idx| sources.get(idx).is_some_and(pair_op_ok))
                            && sop_dst_ok();
                    }
                    match name {
                        "s_andn1_wrexec_b64" | "s_andn2_wrexec_b64" => {
                            sources.first().is_some_and(pair_op_ok)
                        }
                        name if matches!(super::exec::saveexec_op(name), Some((_, false))) => {
                            sources.first().is_some_and(pair_op_ok)
                        }
                        "s_cmp_eq_u64" | "s_cmp_lg_u64" => {
                            sources.len() >= 2
                                && (0..2).any(|idx| {
                                    pair_op_ok(&sources[idx])
                                        && is_cmp_u64_fold_const(inst, &sources[1 - idx])
                                })
                        }
                        "s_cbranch_vccz" | "s_cbranch_vccnz" => is_vcc_reg(reg),
                        "v_cndmask_b32" | "v_add_co_ci_u32" | "v_sub_co_ci_u32"
                        | "v_subrev_co_ci_u32" => {
                            let mask_ok = sources.get(2).is_some_and(pair_op_ok);
                            let data_reads_tracked = sources.iter().take(2).any(|op| match *op {
                                Operand::Scalar { code, dwords } => (0..dwords).any(|i| {
                                    code.checked_add(i)
                                        .and_then(|c| inst.read(Reg::S(c)))
                                        .is_some_and(|rv| {
                                            w32_b64_hi.get(&rv).copied() == Some(v_lo)
                                                || lo_of(rv, &cand_lo, &sop_lo) == Some(v_lo)
                                        })
                                }),
                                _ => false,
                            });
                            mask_ok && !data_reads_tracked
                        }
                        _ => false,
                    }
                };
                let mut bad_los: Vec<Value> = tracked_reads
                    .into_iter()
                    .filter(|&(reg, val, v_lo)| !inst_ok(reg, val, v_lo))
                    .map(|(_, _, v_lo)| v_lo)
                    .collect();
                for (reg, v_lo) in w32_hi_reads {
                    if !w32_hi_ok(reg, v_lo) {
                        bad_los.push(v_lo);
                    }
                }
                for v_lo in bad_los {
                    changed |= prune_val(v_lo, &mut cand_lo, &mut sop_lo);
                }
            }
        }
        if cand_lo.is_empty() {
            return;
        }
    }

    // Forward reachability from existing `Ty::Bool` values over surviving
    // `cand_lo` / `sop_lo` chains so pure-`U32` phi cycles are never promoted.
    let mut reaches_bool: HashSet<Value> = HashSet::new();
    let mut reached_changed = true;
    while reached_changed {
        reached_changed = false;
        for block in &program.blocks {
            for phi in &block.phis {
                if !cand_lo.contains(&phi.value) || reaches_bool.contains(&phi.value) {
                    continue;
                }
                let has_bool = phi.args.iter().any(|&a| {
                    a != phi.value && (ty_of(types, a) == Ty::Bool || reaches_bool.contains(&a))
                });
                if has_bool {
                    reaches_bool.insert(phi.value);
                    if let Some(hi) = hi_of(phi.value) {
                        reaches_bool.insert(hi);
                    }
                    reached_changed = true;
                }
            }
            for inst in &block.insts {
                let Some(arity) = is_lane_mask_sop(inst.name(), program.wave64) else {
                    continue;
                };
                let Some(&(_, dst_lo)) = inst.writes.iter().find(|(reg, _)| *reg != Reg::Scc)
                else {
                    continue;
                };
                if !sop_lo.contains(&dst_lo) || reaches_bool.contains(&dst_lo) {
                    continue;
                }
                let sources = operands(inst);
                let src_has_bool = (0..usize::from(arity)).any(|idx| {
                    sources.get(idx).is_some_and(|op| match *op {
                        Operand::Scalar { code, .. } => inst.read(Reg::S(code)).is_some_and(|v| {
                            ty_of(types, v) == Ty::Bool || reaches_bool.contains(&v)
                        }),
                        _ => false,
                    })
                });
                if src_has_bool {
                    reaches_bool.insert(dst_lo);
                    if let Some(hi) = hi_of(dst_lo) {
                        reaches_bool.insert(hi);
                    }
                    reached_changed = true;
                }
            }
        }
    }

    let mut promoted: HashSet<Value> = HashSet::new();
    for &lo in &cand_lo {
        if !reaches_bool.contains(&lo) {
            continue;
        }
        promoted.insert(lo);
        types.insert(lo, Ty::Bool);
        if program.wave64
            && let Some(hi) = cand_pairs.get(&lo).copied()
        {
            promoted.insert(hi);
            types.insert(hi, Ty::Bool);
        }
    }
    let mut phi_used_sop: HashSet<Value> = HashSet::new();
    let mut back_changed = true;
    while back_changed {
        back_changed = false;
        for block in &program.blocks {
            for phi in &block.phis {
                if promoted.contains(&phi.value) || phi_used_sop.contains(&phi.value) {
                    for &arg in &phi.args {
                        if arg != phi.value {
                            back_changed |= phi_used_sop.insert(arg);
                        }
                    }
                }
            }
            for inst in &block.insts {
                let Some(arity) = is_lane_mask_sop(inst.name(), program.wave64) else {
                    continue;
                };
                let Some(&(_, dst_lo)) = inst.writes.iter().find(|(reg, _)| *reg != Reg::Scc)
                else {
                    continue;
                };
                if !phi_used_sop.contains(&dst_lo) && !reaches_bool.contains(&dst_lo) {
                    continue;
                }
                for op in operands(inst).iter().take(usize::from(arity)) {
                    if let Operand::Scalar { code, .. } = *op
                        && let Some(src_val) = inst.read(Reg::S(code))
                        && sop_lo.contains(&src_val)
                    {
                        back_changed |= phi_used_sop.insert(src_val);
                    }
                }
            }
        }
    }
    for &lo in &sgpr_cselect_lo {
        if !sop_lo.contains(&lo) || (!reaches_bool.contains(&lo) && !phi_used_sop.contains(&lo)) {
            continue;
        }
        promoted.insert(lo);
        types.insert(lo, Ty::Bool);
        if program.wave64
            && let Some(hi) = sgpr_cselect_pairs.get(&lo).copied()
        {
            promoted.insert(hi);
            types.insert(hi, Ty::Bool);
        }
    }
    if promoted.is_empty() {
        return;
    }

    converge_forward_types(program, types, is_graphics, mask_high, &promoted);
}

fn is_bool_or_fold_const_pair(inst: &Inst, operand: &Operand, types: &HashMap<Value, Ty>) -> bool {
    bool_pair(inst, operand, types) || matches!(operand, Operand::Const(128 | 193))
}

fn bool_dword(
    inst: &Inst,
    operand: &Operand,
    types: &HashMap<Value, Ty>,
    mask_high: &std::collections::HashSet<Value>,
) -> bool {
    let Operand::Scalar { code, dwords: 1 } = *operand else {
        return false;
    };
    code != crate::ir::EXEC + 1
        && code != crate::ir::VCC + 1
        && inst
            .read(Reg::S(code))
            .is_some_and(|v| types.get(&v).copied() == Some(Ty::Bool) && !mask_high.contains(&v))
}

fn fold_const_dword(operand: &Operand) -> bool {
    matches!(*operand, Operand::Const(128) | Operand::Const(193))
}

fn is_bool_or_fold_const_dword(
    inst: &Inst,
    operand: &Operand,
    types: &HashMap<Value, Ty>,
    mask_high: &std::collections::HashSet<Value>,
) -> bool {
    bool_dword(inst, operand, types, mask_high) || fold_const_dword(operand)
}

fn result_type(
    name: &str,
    inst: &Inst,
    reg: Reg,
    types: &HashMap<Value, Ty>,
    is_graphics: bool,
    wave64: bool,
    mask_high: &std::collections::HashSet<Value>,
) -> Ty {
    if name.starts_with("v_cmp_")
        || name.starts_with("v_cmpx_")
        || name.starts_with("s_cmp_")
        || name.starts_with("s_cmpk_")
        || name.starts_with("s_bitcmp")
        || name.contains("saveexec")
        || name.contains("wrexec")
        || reg == Reg::Scc
    {
        return Ty::Bool;
    }
    match name {
        "v_cndmask_b32" => Ty::U32,
        "v_fmac_f32" | "v_fmac_legacy_f32" | "v_mac_f32" | "v_fma_mix_f32" | "v_dot2_f32_f16"
        | "v_dot2c_f32_f16" => Ty::F32,
        "s_mov_b64" => {
            if is_exec_reg(reg) {
                return Ty::Bool;
            }
            let Some(source) = operands(inst).first() else {
                return Ty::U32;
            };
            if bool_pair(inst, source, types)
                || (is_vcc_reg(reg) && matches!(source, Operand::Const(128 | 193)))
            {
                Ty::Bool
            } else {
                Ty::U32
            }
        }
        "s_not_b64" => {
            if is_exec_reg(reg) {
                return Ty::Bool;
            }
            let Some(source) = operands(inst).first() else {
                return Ty::U32;
            };
            if bool_pair(inst, source, types) {
                Ty::Bool
            } else {
                Ty::U32
            }
        }
        "s_wqm_b64" => {
            if is_exec_reg(reg) || is_vcc_reg(reg) {
                return Ty::Bool;
            }
            let Some(source) = operands(inst).first() else {
                return Ty::U32;
            };
            if bool_pair(inst, source, types) {
                Ty::Bool
            } else {
                Ty::U32
            }
        }
        "s_wqm_b32" => {
            if is_exec_reg(reg) || (!wave64 && reg == Reg::S(crate::ir::VCC)) {
                return Ty::Bool;
            }
            if !wave64
                && reg != Reg::S(crate::ir::VCC + 1)
                && operands(inst)
                    .first()
                    .is_some_and(|source| bool_dword(inst, source, types, mask_high))
            {
                Ty::Bool
            } else {
                Ty::U32
            }
        }
        "s_cselect_b32" | "s_and_b32" | "s_or_b32" | "s_xor_b32" | "s_andn2_b32" | "s_orn2_b32"
        | "s_nand_b32" | "s_nor_b32" | "s_xnor_b32" => {
            // EXEC is always a per-invocation boolean; in wave32 `vcc_lo` and
            // `s0..s105` become `Ty::Bool` when combining mask dwords (or one
            // with inline `0`/`-1` in graphics, or with an integer in compute
            // when writing `vcc_lo`), while wave32 `vcc_hi` is always `Ty::U32`.
            if is_exec_reg(reg) {
                Ty::Bool
            } else if !wave64 && reg == Reg::S(crate::ir::VCC) {
                let sources = operands(inst);
                if sources.len() >= 2
                    && (bool_dword(inst, &sources[0], types, mask_high)
                        || bool_dword(inst, &sources[1], types, mask_high))
                    && (!is_graphics
                        || (is_bool_or_fold_const_dword(inst, &sources[0], types, mask_high)
                            && is_bool_or_fold_const_dword(inst, &sources[1], types, mask_high)))
                {
                    Ty::Bool
                } else {
                    Ty::U32
                }
            } else if is_graphics && !wave64 && matches!(reg, Reg::S(dst) if dst < crate::ir::VCC) {
                let sources = operands(inst);
                if sources.len() >= 2
                    && (bool_dword(inst, &sources[0], types, mask_high)
                        || bool_dword(inst, &sources[1], types, mask_high))
                    && is_bool_or_fold_const_dword(inst, &sources[0], types, mask_high)
                    && is_bool_or_fold_const_dword(inst, &sources[1], types, mask_high)
                {
                    Ty::Bool
                } else {
                    Ty::U32
                }
            } else {
                Ty::U32
            }
        }
        "s_not_b32" => {
            if is_exec_reg(reg) {
                Ty::Bool
            } else if !wave64
                && (reg == Reg::S(crate::ir::VCC)
                    || (is_graphics && matches!(reg, Reg::S(dst) if dst < crate::ir::VCC)))
            {
                if operands(inst)
                    .first()
                    .is_some_and(|source| bool_dword(inst, source, types, mask_high))
                {
                    Ty::Bool
                } else {
                    Ty::U32
                }
            } else {
                Ty::U32
            }
        }
        "s_cselect_b64" => {
            if is_exec_reg(reg) {
                return Ty::Bool;
            }
            let sources = operands(inst);
            if sources.len() >= 2
                && ((bool_pair(inst, &sources[0], types) && bool_pair(inst, &sources[1], types))
                    || ((is_graphics || is_vcc_reg(reg))
                        && (bool_pair(inst, &sources[0], types)
                            || bool_pair(inst, &sources[1], types))
                        && is_bool_or_fold_const_pair(inst, &sources[0], types)
                        && is_bool_or_fold_const_pair(inst, &sources[1], types)))
            {
                Ty::Bool
            } else {
                Ty::U32
            }
        }
        "s_cmov_b32" => {
            if is_exec_reg(reg) {
                Ty::Bool
            } else if !wave64
                && (reg == Reg::S(crate::ir::VCC)
                    || (is_graphics && matches!(reg, Reg::S(dst) if dst < crate::ir::VCC)))
            {
                if let crate::gfx10::Fields::Sop {
                    dst: Some(dst_op),
                    src,
                    ..
                } = &inst.fields
                    && let Some(src0) = src.first()
                    && (bool_dword(inst, src0, types, mask_high)
                        || bool_dword(inst, dst_op, types, mask_high))
                    && (!is_graphics
                        || (is_bool_or_fold_const_dword(inst, src0, types, mask_high)
                            && is_bool_or_fold_const_dword(inst, dst_op, types, mask_high)))
                {
                    Ty::Bool
                } else {
                    Ty::U32
                }
            } else {
                Ty::U32
            }
        }
        "s_cmov_b64" => {
            if is_exec_reg(reg) {
                return Ty::Bool;
            }
            if let crate::gfx10::Fields::Sop {
                dst: Some(dst_op),
                src,
                ..
            } = &inst.fields
                && let Some(src0) = src.first()
                && ((bool_pair(inst, src0, types) && bool_pair(inst, dst_op, types))
                    || ((is_graphics || is_vcc_reg(reg))
                        && (bool_pair(inst, src0, types) || bool_pair(inst, dst_op, types))
                        && is_bool_or_fold_const_pair(inst, src0, types)
                        && is_bool_or_fold_const_pair(inst, dst_op, types)))
            {
                Ty::Bool
            } else {
                Ty::U32
            }
        }
        "s_bfm_b32" | "s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32" | "s_quadmask_b32"
        | "s_bitset0_b32" | "s_bitset1_b32" | "s_bitset0_b64" | "s_bitset1_b64" => {
            if is_exec_reg(reg) { Ty::Bool } else { Ty::U32 }
        }
        "s_and_b64" | "s_or_b64" | "s_xor_b64" | "s_andn2_b64" | "s_orn2_b64" | "s_nand_b64"
        | "s_nor_b64" | "s_xnor_b64" => {
            if is_exec_reg(reg) {
                return Ty::Bool;
            }
            let sources = operands(inst);
            if sources.len() >= 2
                && ((bool_pair(inst, &sources[0], types) && bool_pair(inst, &sources[1], types))
                    || (is_vcc_reg(reg)
                        && (bool_pair(inst, &sources[0], types)
                            || bool_pair(inst, &sources[1], types)))
                    || (is_graphics
                        && (bool_pair(inst, &sources[0], types)
                            || bool_pair(inst, &sources[1], types))
                        && is_bool_or_fold_const_pair(inst, &sources[0], types)
                        && is_bool_or_fold_const_pair(inst, &sources[1], types)))
            {
                Ty::Bool
            } else {
                Ty::U32
            }
        }
        "v_mov_b32" => {
            if is_exec_reg(reg) {
                return Ty::Bool;
            }
            if let crate::gfx10::Fields::Valu(v) = &inst.fields {
                if v.abs != 0 || v.neg != 0 || v.clamp || v.omod != 0 {
                    return Ty::F32;
                }
                if let Some(sdwa) = v.sdwa
                    && (sdwa.sext != 0 || sdwa.src_sel[0] != 6 || sdwa.dst_sel != 6)
                {
                    return Ty::U32;
                }
            }
            let Some(source) = operands(inst).first() else {
                return Ty::U32;
            };
            if mask_operand(source).is_some() || inline_bits(source).is_some() {
                return Ty::U32;
            }
            let source = match *source {
                Operand::Vector { reg, .. } => Reg::V(reg),
                Operand::Scalar { code, .. } => Reg::S(code),
                _ => return Ty::U32,
            };
            inst.read(source)
                .and_then(|value| types.get(&value).copied())
                .filter(|&ty| ty != Ty::Bool)
                .unwrap_or(Ty::U32)
        }
        "s_mov_b32" => {
            if is_exec_reg(reg) {
                return Ty::Bool;
            }
            let Some(source) = operands(inst).first() else {
                return Ty::U32;
            };
            if mask_operand(source).is_some() || inline_bits(source).is_some() {
                return Ty::U32;
            }
            match *source {
                Operand::Vector { reg: vreg, .. } => inst
                    .read(Reg::V(vreg))
                    .and_then(|value| types.get(&value).copied())
                    .unwrap_or(Ty::U32),
                Operand::Scalar { code, .. } => {
                    let Some(val) = inst.read(Reg::S(code)) else {
                        return Ty::U32;
                    };
                    let src_ty = types.get(&val).copied().unwrap_or(Ty::U32);
                    if src_ty == Ty::Bool {
                        let bool_dst = matches!(reg, Reg::S(dst) if dst <= crate::ir::VCC);
                        let is_hi = code == crate::ir::EXEC + 1
                            || code == crate::ir::VCC + 1
                            || mask_high.contains(&val);
                        if bool_dst && !wave64 && !is_hi {
                            Ty::Bool
                        } else {
                            Ty::U32
                        }
                    } else {
                        src_ty
                    }
                }
                _ => Ty::U32,
            }
        }
        name if super::wide::is_wide_op(name) => super::wide::wide_result_type(name, reg),
        name if alu_spec(name).is_some() => alu_spec(name).expect("checked").result,
        _ => Ty::U32,
    }
}

fn phi_type(phi: &crate::ir::Phi, types: &HashMap<Value, Ty>) -> Ty {
    if is_exec_reg(phi.reg) {
        return Ty::Bool;
    }
    let mut any = false;
    let mut all_bool = true;
    let mut all_f32 = true;
    for &arg in &phi.args {
        if arg == phi.value {
            continue;
        }
        any = true;
        let ty = types.get(&arg).copied().unwrap_or(Ty::U32);
        all_bool &= ty == Ty::Bool;
        all_f32 &= ty == Ty::F32;
    }
    if !any {
        Ty::U32
    } else if all_bool {
        Ty::Bool
    } else if all_f32 {
        Ty::F32
    } else {
        Ty::U32
    }
}
