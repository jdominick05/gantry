//! RFC 0012 typed buffer formats: the static `tbuffer_{load,store}_format_*`
//! and runtime-format `buffer_{load,store}_format_*` opcodes, including the
//! packed codes (RFC 0012 §7.3) and `d16` forms.
//!
//! A row holds the conversion class, component count, texel byte size, and per-
//! component `(width, bit_offset, dword_index)`. Every buffer format code
//! `1..=77` (including packed `10_11_11_*` `30..=36`, `11_11_10_*` `37..=43`,
//! `10_10_10_2_*` `44..=49`, and `2_10_10_10_*` `50..=55` under Reading M of
//! RFC 0012 §7.3) has an exact row. Code `0` and `78..=127` (image-only codes
//! start at 128) are invalid: static `tbuffer_*` refuses them as
//! `"tbuffer format code"`, and runtime `buffer_*_format_*` treats them as
//! unbound (`(0,0,0,0)` on load, dropped store).
use super::alu_spec::{MIX_SUBNORMAL_SCALE, MIX_U32S};
use super::inline_bits;
use super::memory_helpers::{MubufOp, SubwordKind, parse_mubuf};
use super::work_count::{self, Work};
use super::*;

/// The conversion class of a buffer format (RFC 0012 section 6).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum FormatClass {
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Float,
}

/// One buffer format: `comps` fields with per-component `(width, shift, dword)`,
/// converted as `class`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct FormatRow {
    pub(super) class: FormatClass,
    pub(super) comps: u8,
    pub(super) bits: u8,
    pub(super) widths: [u8; 4],
    pub(super) shifts: [u8; 4],
    pub(super) dwords: [u8; 4],
    pub(super) bytes: u8,
}

impl FormatClass {
    /// The class number the conversion functions take as an argument.
    pub(super) const fn code(self) -> u32 {
        self as u32
    }
}

impl FormatRow {
    const fn uniform(class: FormatClass, comps: u8, bits: u8) -> Self {
        let mut widths = [32u8; 4];
        let mut shifts = [0u8; 4];
        let mut dwords = [0u8; 4];
        let mut i = 0;
        while i < comps as usize {
            widths[i] = bits;
            let bit = i as u8 * bits;
            dwords[i] = bit / 32;
            shifts[i] = bit % 32;
            i += 1;
        }
        Self {
            class,
            comps,
            bits,
            widths,
            shifts,
            dwords,
            bytes: comps * bits / 8,
        }
    }

    const fn packed(class: FormatClass, widths: [u8; 4], shifts: [u8; 4]) -> Self {
        let comps = if widths[3] == 0 { 3 } else { 4 };
        let w = [
            widths[0],
            widths[1],
            widths[2],
            if comps == 3 { 32 } else { widths[3] },
        ];
        Self {
            class,
            comps,
            bits: widths[0],
            widths: w,
            shifts,
            dwords: [0; 4],
            bytes: 4,
        }
    }

    pub(super) const fn texel_bytes(self) -> u32 {
        self.bytes as u32
    }

    /// Natural component alignment in bytes (RDNA2 §8.1.7): 1 for 8-bit uniform
    /// formats, 2 for 16-bit uniform formats, and 4 for 32-bit uniform or
    /// packed 32-bit formats.
    pub(super) const fn component_align_bytes(self) -> u32 {
        match self.widths[0] {
            8 => 1,
            16 => 2,
            _ => 4,
        }
    }

    /// The `(dword, shift)` of component `index` inside the texel.
    pub(super) const fn field(self, index: u8) -> (usize, u32) {
        let i = index as usize;
        (self.dwords[i] as usize, self.shifts[i] as u32)
    }

    pub(super) const fn comp_bits(self, index: u8) -> u8 {
        self.widths[index as usize]
    }

    pub(super) const fn is_packed_float(self) -> bool {
        matches!(self.class, FormatClass::Float)
            && (self.widths[0] == 10
                || self.widths[0] == 11
                || self.widths[2] == 10
                || self.widths[2] == 11)
    }
}

/// The row for BUF_FMT code `code` (`1..=77`), or `None` for invalid or
/// unnamed codes (`0` and `78..=127`).
pub(super) fn format_row(code: u8) -> Option<FormatRow> {
    use FormatClass::*;
    const SIX: [FormatClass; 6] = [Unorm, Snorm, Uscaled, Sscaled, Uint, Sint];
    const SEVEN: [FormatClass; 7] = [Unorm, Snorm, Uscaled, Sscaled, Uint, Sint, Float];
    const WORD: [FormatClass; 3] = [Uint, Sint, Float];
    // Packed formats per RFC 0012 §7.3 (Reading M, MSB-first channel order).
    match code {
        30..=36 => {
            let class = SEVEN[usize::from(code - 30)];
            return Some(FormatRow::packed(class, [11, 11, 10, 0], [0, 11, 22, 0]));
        }
        37..=43 => {
            let class = SEVEN[usize::from(code - 37)];
            return Some(FormatRow::packed(class, [10, 11, 11, 0], [0, 10, 21, 0]));
        }
        44..=49 => {
            let class = SIX[usize::from(code - 44)];
            return Some(FormatRow::packed(class, [2, 10, 10, 10], [0, 2, 12, 22]));
        }
        50..=55 => {
            let class = SIX[usize::from(code - 50)];
            return Some(FormatRow::packed(class, [10, 10, 10, 2], [0, 10, 20, 30]));
        }
        _ => {}
    }
    let (first, bits, comps, classes): (u8, u8, u8, &[FormatClass]) = match code {
        1..=6 => (1, 8, 1, &SIX),
        7..=13 => (7, 16, 1, &SEVEN),
        14..=19 => (14, 8, 2, &SIX),
        20..=22 => (20, 32, 1, &WORD),
        23..=29 => (23, 16, 2, &SEVEN),
        56..=61 => (56, 8, 4, &SIX),
        62..=64 => (62, 32, 2, &WORD),
        65..=71 => (65, 16, 4, &SEVEN),
        72..=74 => (72, 32, 3, &WORD),
        75..=77 => (75, 32, 4, &WORD),
        _ => return None,
    };
    Some(FormatRow::uniform(
        classes[usize::from(code - first)],
        comps,
        bits,
    ))
}

/// The four `u32` words stored in the runtime format lookup table for `code`
/// (`0..128`). Unbound/invalid codes carry `texel_bytes = 0` and safe dummy
/// widths `32` so `decode`/`encode` never divide by zero or shift by `>= 32`.
pub(super) fn table_row_words(code: u8) -> [u32; 4] {
    let Some(row) = format_row(code) else {
        return [(FormatClass::Uint.code() << 16) | (4 << 24), 0x2020_2020, 0, 0];
    };
    let pack = |arr: [u8; 4]| {
        u32::from(arr[0])
            | (u32::from(arr[1]) << 8)
            | (u32::from(arr[2]) << 16)
            | (u32::from(arr[3]) << 24)
    };
    let x = row.texel_bytes()
        | (u32::from(row.comps) << 8)
        | (row.class.code() << 16)
        | (row.component_align_bytes() << 24);
    [x, pack(row.widths), pack(row.shifts), pack(row.dwords)]
}

/// A `{tbuffer,buffer}_{load,store}_format_*` opcode: direction, component
/// count, whether format/DST_SEL come from V# word 3, and `d16` packing.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct TypedOp {
    pub(super) store: bool,
    pub(super) comps: u8,
    pub(super) runtime: bool,
    pub(super) d16: bool,
    pub(super) d16_hi: bool,
}

impl TypedOp {
    pub(super) const fn vgprs(self) -> usize {
        if self.d16 {
            (self.comps as usize).div_ceil(2)
        } else {
            self.comps as usize
        }
    }
}

pub(super) fn parse_typed_buffer(name: &str) -> Option<TypedOp> {
    let (runtime, store, rest) = if let Some(rest) = name.strip_prefix("tbuffer_load_format_") {
        (false, false, rest)
    } else if let Some(rest) = name.strip_prefix("tbuffer_store_format_") {
        (false, true, rest)
    } else if let Some(rest) = name.strip_prefix("buffer_load_format_") {
        (true, false, rest)
    } else {
        (true, true, name.strip_prefix("buffer_store_format_")?)
    };
    if runtime && rest == "d16_hi_x" {
        return Some(TypedOp {
            store,
            comps: 1,
            runtime: true,
            d16: true,
            d16_hi: true,
        });
    }
    let (d16, suffix) = if let Some(suffix) = rest.strip_prefix("d16_") {
        (true, suffix)
    } else {
        (false, rest)
    };
    let comps = match suffix {
        "x" => 1,
        "xy" => 2,
        "xyz" => 3,
        "xyzw" => 4,
        _ => return None,
    };
    Some(TypedOp {
        store,
        comps,
        runtime,
        d16,
        d16_hi: false,
    })
}

/// The VGPR whose upper or lower 16-bit half is preserved by a `d16` buffer
/// load (`x`, `hi_x`, `xyz` and the subword `d16{,_hi}` loads), or `None` when
/// every written VGPR is overwritten in full (`xy`, `xyzw`, non-`d16`).
pub(super) fn buffer_d16_kept_reg(inst: &Inst) -> Option<u8> {
    let name = inst.name();
    let Fields::Buffer {
        data: Some(Operand::Vector { reg, .. }),
        ..
    } = &inst.fields
    else {
        return None;
    };
    match name {
        "buffer_load_ubyte_d16"
        | "buffer_load_ubyte_d16_hi"
        | "buffer_load_sbyte_d16"
        | "buffer_load_sbyte_d16_hi"
        | "buffer_load_short_d16"
        | "buffer_load_short_d16_hi"
        | "buffer_load_format_d16_x"
        | "buffer_load_format_d16_hi_x"
        | "tbuffer_load_format_d16_x" => Some(*reg),
        "buffer_load_format_d16_xyz" | "tbuffer_load_format_d16_xyz" => Some(*reg + 1),
        _ => None,
    }
}

/// The typed access an instruction names and its static format row (`None` for
/// runtime-format ops or static codes `format_row` does not decode).
pub(super) fn typed_access(inst: &Inst) -> Option<(TypedOp, Option<FormatRow>)> {
    let op = parse_typed_buffer(inst.name())?;
    let Fields::Buffer { format, .. } = &inst.fields else {
        return None;
    };
    Some((op, format.and_then(format_row)))
}

/// Whether `inst` is a runtime-format `buffer_{load,store}_format_*` op.
pub(super) fn is_runtime_format(inst: &Inst) -> bool {
    parse_typed_buffer(inst.name()).is_some_and(|op| op.runtime)
}

/// The instruction that writes each scalar value of a program. The map is built at the first
/// question and kept: building it walks the whole program, too much to repeat for each
/// buffer instruction.
pub(super) struct ScalarDefs<'a> {
    program: &'a Program,
    map: std::cell::OnceCell<HashMap<Value, &'a Inst>>,
}

impl<'a> ScalarDefs<'a> {
    pub(super) fn new(program: &'a Program) -> Self {
        Self {
            program,
            map: std::cell::OnceCell::new(),
        }
    }

    fn get(&self, value: Value) -> Option<&'a Inst> {
        let program = self.program;
        let map = self.map.get_or_init(|| {
            work_count::count(Work::ScalarDefMaps);
            program
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .flat_map(|i| {
                    i.writes
                        .iter()
                        .filter_map(move |&(reg, v)| matches!(reg, Reg::S(_)).then_some((v, i)))
                })
                .collect()
        });
        map.get(&value).copied()
    }
}

/// Whether `val` is statically known to have bit 23 (`ADD_TID_ENABLE`) == 0,
/// either as a constant in `const_u32` or as the output of an `s_and_b32` mask
/// whose constant operand has bit 23 cleared (following `s_mov_b32` copies).
pub(super) fn value_has_bit23_zero<'a>(
    scalar_defs: &ScalarDefs<'a>,
    const_u32: &HashMap<Value, u32>,
    mut val: Value,
) -> bool {
    for _ in 0..8 {
        if let Some(&c) = const_u32.get(&val) {
            return (c >> 23) & 1 == 0;
        }
        let Some(inst) = scalar_defs.get(val) else {
            return false;
        };
        match inst.name() {
            "s_mov_b32" => {
                if let Some(Operand::Scalar { code, .. }) = operands(inst).first().copied()
                    && let Some(src_val) = inst.read(Reg::S(code))
                {
                    val = src_val;
                    continue;
                }
                return false;
            }
            "s_and_b32" => {
                for op in operands(inst) {
                    let known = inline_bits(&op).or_else(|| match op {
                        Operand::Literal(bits) => Some(*bits),
                        Operand::Scalar { code, .. } => inst
                            .read(Reg::S(*code))
                            .and_then(|v| const_u32.get(&v).copied()),
                        _ => None,
                    });
                    if let Some(bits) = known
                        && (bits >> 23) & 1 == 0
                    {
                        return true;
                    }
                }
                return false;
            }
            _ => return false,
        }
    }
    false
}

pub(super) fn program_uses_runtime_add_tid(
    program: &Program,
    const_u32: &HashMap<Value, u32>,
) -> bool {
    let scalar_defs = ScalarDefs::new(program);
    program.blocks.iter().flat_map(|b| &b.insts).any(|inst| {
        if !is_runtime_format(inst) {
            return false;
        }
        let Fields::Buffer {
            rsrc: Operand::Scalar { code, .. },
            ..
        } = &inst.fields
        else {
            return true;
        };
        match inst.read(Reg::S(*code + 3)) {
            Some(val) => !value_has_bit23_zero(&scalar_defs, const_u32, val),
            None => true,
        }
    })
}

pub(super) fn program_uses_runtime_format(program: &Program) -> bool {
    program
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(is_runtime_format)
}

pub(super) fn program_uses_buffer_d16(program: &Program) -> bool {
    program
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(|inst| buffer_d16_kept_reg(inst).is_some())
}

pub(super) fn program_uses_packed_float(program: &Program) -> bool {
    program.blocks.iter().flat_map(|b| &b.insts).any(|inst| {
        typed_access(inst)
            .is_some_and(|(op, row)| op.runtime || row.is_some_and(FormatRow::is_packed_float))
    })
}

/// The existing MUBUF access whose width and alignment a static `tbuffer_*`
/// access shares, so the bounds check and helpers are the same code.
pub(super) fn memory_op(op: TypedOp, row: Option<FormatRow>) -> MubufOp {
    let bytes = row.map_or(4, FormatRow::texel_bytes);
    match (op.store, bytes) {
        (false, 1) => MubufOp::LoadSubword(SubwordKind::U8),
        (false, 2) => MubufOp::LoadSubword(SubwordKind::U16),
        (false, _) => MubufOp::LoadDwords(bytes / 4),
        (true, 1) => MubufOp::StoreSubword { is_16bit: false },
        (true, 2) => MubufOp::StoreSubword { is_16bit: true },
        (true, _) => MubufOp::StoreDwords(bytes / 4),
    }
}

/// The MUBUF access of `inst`: an untyped/subword opcode, or the access a
/// static `tbuffer_*` opcode shares with one. Runtime-format ops return `None`
/// and use [`runtime_buffer_format_inst`].
pub(super) fn mubuf_op(inst: &Inst) -> Option<MubufOp> {
    parse_mubuf(inst.name()).or_else(|| {
        let (op, row) = typed_access(inst)?;
        (!op.runtime).then(|| memory_op(op, row))
    })
}

/// Constants needed for `f11`/`f10` conversion in `decode` and `encode`.
pub(super) fn packed_float_literals(u32s: &mut Vec<u32>, _f32s: &mut Vec<u32>) {
    u32s.extend([
        5, 6, 10, 11, 17, 18, 23, 112, 113, 130, 131, 136, 0x1F, 0x3F, 0x3DF, 0x3E0, 0x3F0, 0x7BF,
        0x7C0, 0x7E0,
    ]);
}

/// Constants needed for `d16` half packing/saturation (`saturate16`,
/// `insert_half`, `f32_to_f16_truncated` already uses `typed_literals`).
pub(super) fn d16_format_literals(u32s: &mut Vec<u32>, _f32s: &mut Vec<u32>) {
    u32s.extend([0xFFFF, 0xFFFF_0000, 0x7FFF, 0xFFFF_8000, 16, 0x7C00, 0x7E00]);
}

/// The constants of the conversion functions (`emit_stage/typed.rs`) and of a
/// call to them: the helpers read the same set for every row, because the row
/// is data to them.
pub(super) fn typed_literals(
    row: Option<FormatRow>,
    d16: bool,
    u32s: &mut Vec<u32>,
    f32s: &mut Vec<u32>,
    u64s: &mut Vec<u64>,
) {
    // The class codes, and the row's width, bit offset and dword of each field.
    u32s.extend(0..=6);
    if let Some(row) = row {
        for index in 0..row.comps {
            u32s.push(u32::from(row.comp_bits(index)));
            let (dword, shift) = row.field(index);
            u32s.extend([dword as u32, shift]);
        }
        if row.is_packed_float() {
            packed_float_literals(u32s, f32s);
        }
    }
    if d16 {
        d16_format_literals(u32s, f32s);
    }
    u32s.extend([
        u32::MAX,
        3,
        16,
        31,
        32,
        63,
        126,
        150,
        23,
        13,
        0x7BFF,
        0x7C00,
        0x7E00,
        0x8000,
        0x7F_FFFF,
        0x80_0000,
        0x7FFF_FFFF,
        0x7F80_0000,
        0x3F80_0000,
        0x4780_0000,
        0x3880_0000,
        0x3800_0000,
    ]);
    // `half_to_f32`'s constants, and the float bounds of the scaled classes.
    u32s.extend(MIX_U32S);
    f32s.extend([
        MIX_SUBNORMAL_SCALE,
        0.0f32.to_bits(),
        1.0f32.to_bits(),
        (-1.0f32).to_bits(),
    ]);
    u64s.push(1);
}

/// Constants needed for runtime-format `buffer_{load,store}_format_*`
/// (table rows, word3 bitmasks, swizzle/ADD_TID constants, and subword/dword
/// dispatch constants).
pub(super) fn runtime_format_literals(
    inst: &Inst,
    op: TypedOp,
    u32s: &mut Vec<u32>,
    f32s: &mut Vec<u32>,
    u64s: &mut Vec<u64>,
) {
    typed_literals(None, op.d16, u32s, f32s, u64s);
    packed_float_literals(u32s, f32s);
    for code in 0..128u8 {
        u32s.extend(table_row_words(code));
    }
    u32s.extend([
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        12,
        16,
        21,
        23,
        24,
        28,
        30,
        31,
        32,
        63,
        128,
        0x7F,
        0xFF,
        0xFFFF,
        0x3FFF,
        0xFFFF_FFFC,
        0x00FF_FFFF,
        0xFFFF_FF00,
        0x3F80_0000,
        SCOPE_DEVICE,
        MEMORY_SEMANTICS_RELAXED,
    ]);
    u64s.extend([
        0,
        1,
        2,
        3,
        4,
        6,
        8,
        12,
        16,
        0xFFFF_FFFF_FFFF_FFFC,
        0xFFFF_FFFF_FFFF_FFFE,
        u64::MAX,
        VSHARP_HALF_LIMIT,
    ]);
    if let Fields::Buffer { offset, .. } = &inst.fields {
        u64s.push(u64::from(*offset));
        u64s.push(u64::from(*offset & !1));
        u64s.push(u64::from(*offset & !3));
    }
}
