//! RFC 0012 TV1: `tbuffer_{load,store}_format_*` with a static `FORMAT`.
//!
//! Every case executes the emitted module with the interpreter in
//! `tests/mod.rs` and compares memory and VGPR results with a CPU reference
//! that implements RFC 0012 section 6 on its own: exact `f64` arithmetic and a
//! search over the 31 744 finite `f16` values, not the emitter's integer
//! lowering. The hand-encoded words are the same programs as `bin/mubuf/tbuffer.rs`.
use super::*;
use crate::io::Input;
use std::collections::BTreeMap;

const OUT: u64 = 0x0000_0001_0000_1000;
const BUF: u64 = 0x0000_0002_0000_0100;
const S_ENDPGM: u32 = 0xBF81_0000;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Float,
}

#[derive(Clone, Copy, Debug)]
struct Fmt {
    code: u8,
    class: Class,
    bits: u32,
    comps: u32,
}

impl Fmt {
    fn texel(self) -> u32 {
        self.bits * self.comps / 8
    }
}

/// RFC 0012 section 7.1, the codes of equal-width fields.
fn formats() -> Vec<Fmt> {
    use Class::*;
    const SIX: [Class; 6] = [Unorm, Snorm, Uscaled, Sscaled, Uint, Sint];
    const SEVEN: [Class; 7] = [Unorm, Snorm, Uscaled, Sscaled, Uint, Sint, Float];
    const WORD: [Class; 3] = [Uint, Sint, Float];
    let families: [(u8, u32, u32, &[Class]); 10] = [
        (1, 8, 1, &SIX),
        (7, 16, 1, &SEVEN),
        (14, 8, 2, &SIX),
        (20, 32, 1, &WORD),
        (23, 16, 2, &SEVEN),
        (56, 8, 4, &SIX),
        (62, 32, 2, &WORD),
        (65, 16, 4, &SEVEN),
        (72, 32, 3, &WORD),
        (75, 32, 4, &WORD),
    ];
    let mut all = Vec::new();
    for (first, bits, comps, classes) in families {
        for (i, class) in classes.iter().enumerate() {
            all.push(Fmt {
                code: first + i as u8,
                class: *class,
                bits,
                comps,
            });
        }
    }
    all
}

fn mask(bits: u32) -> u32 {
    if bits == 32 {
        u32::MAX
    } else {
        (1 << bits) - 1
    }
}

fn sext(field: u32, bits: u32) -> i32 {
    if bits == 32 {
        field as i32
    } else {
        ((field << (32 - bits)) as i32) >> (32 - bits)
    }
}

/// The value of finite non-negative `f16` bits.
fn f16_value(h: u32) -> f64 {
    let (e, m) = ((h >> 10) & 31, h & 0x3FF);
    if e == 0 {
        f64::from(m) * 2f64.powi(-24)
    } else {
        f64::from(1024 + m) * 2f64.powi(e as i32 - 25)
    }
}

/// `f32` bits to `f16` bits rounding toward zero: the largest finite `f16`
/// whose magnitude does not exceed the source's.
fn f16_toward_zero(src: u32) -> u32 {
    let x = f32::from_bits(src);
    let sign = (src >> 16) & 0x8000;
    if x.is_nan() {
        return 0x7E00;
    }
    if x.is_infinite() {
        return sign | 0x7C00;
    }
    let magnitude = f64::from(x).abs();
    let (mut low, mut high) = (0u32, 0x7BFFu32);
    while low < high {
        let mid = (low + high).div_ceil(2);
        if f16_value(mid) <= magnitude {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    sign | low
}

/// Section 6.2: the field a source's 32 bits store as.
fn reference_store(fmt: Fmt, src: u32) -> u32 {
    let bits = fmt.bits;
    let x = f32::from_bits(src);
    match fmt.class {
        Class::Unorm => {
            if x.is_nan() {
                return 0;
            }
            (f64::from(x).clamp(0.0, 1.0) * f64::from(mask(bits)) + 0.5).floor() as u32
        }
        Class::Snorm => {
            if x.is_nan() {
                return 0;
            }
            let scaled = f64::from(x).clamp(-1.0, 1.0) * f64::from((1u32 << (bits - 1)) - 1);
            let rounded = if scaled >= 0.0 {
                (scaled + 0.5).floor()
            } else {
                (scaled - 0.5).ceil()
            };
            (rounded as i32 as u32) & mask(bits)
        }
        Class::Uscaled | Class::Sscaled => {
            if x.is_nan() {
                return 0;
            }
            let (low, high) = if fmt.class == Class::Uscaled {
                (0.0, f64::from(mask(bits)))
            } else {
                (
                    -f64::from(1u32 << (bits - 1)),
                    f64::from((1u32 << (bits - 1)) - 1),
                )
            };
            (f64::from(x).clamp(low, high).round_ties_even() as i32 as u32) & mask(bits)
        }
        Class::Uint => src.min(mask(bits)),
        Class::Sint if bits == 32 => src,
        Class::Sint => {
            let high = (1i64 << (bits - 1)) - 1;
            (i64::from(src as i32).clamp(-high - 1, high) as u32) & mask(bits)
        }
        Class::Float if bits == 32 => src,
        Class::Float => f16_toward_zero(src),
    }
}

/// Section 6.1: the VGPR bits a raw field loads as.
fn reference_load(fmt: Fmt, field: u32) -> u32 {
    let bits = fmt.bits;
    let signed = sext(field, bits);
    match fmt.class {
        Class::Unorm => ((f64::from(field) / f64::from(mask(bits))) as f32).to_bits(),
        Class::Snorm => {
            let top = f64::from((1u32 << (bits - 1)) - 1);
            let quotient = (f64::from(signed) / top) as f32;
            quotient.max(-1.0).to_bits()
        }
        Class::Uscaled => (field as f32).to_bits(),
        Class::Sscaled => (signed as f32).to_bits(),
        Class::Uint => field,
        Class::Sint => signed as u32,
        Class::Float if bits == 32 => field,
        Class::Float => {
            let sign = (field >> 15) << 31;
            if (field >> 10) & 31 == 31 {
                sign | if field & 0x3FF == 0 {
                    0x7F80_0000
                } else {
                    0x7FC0_0000
                }
            } else {
                sign | (f16_value(field & 0x7FFF) as f32).to_bits()
            }
        }
    }
}

/// Section 6 edge inputs, read as f32 bits or as integers by the class.
fn patterns() -> Vec<u32> {
    let mut all = vec![
        0,
        0x8000_0000,
        0x3F80_0000,
        0xBF80_0000,
        0x3F00_0000,
        0x3E80_0000,
        0x3EAA_AAAB,
        0x3F2A_AAAB,
        0x3F7F_FFFF,
        0x3F80_0001,
        0x3F80_1001,
        0x477F_F000,
        0x477F_E000,
        0x477F_EFFF,
        0x4780_0000,
        0x4780_0001,
        0x3880_0000,
        0x387F_C000,
        0x3380_0000,
        0x3300_0000,
        0x337F_FFFF,
        0x0000_0001,
        0x007F_FFFF,
        0x7F7F_FFFF,
        0xFF7F_FFFF,
        0x7F80_0000,
        0xFF80_0000,
        0x7FC0_0000,
        0xFFC0_0001,
        0x7F80_0001,
        0x437F_0000,
        0x437F_8000,
        0x42FE_0000,
        0x42FF_0000,
        0xC2FF_0000,
        0xC300_0000,
        0xC300_0001,
        0x477F_FF00,
        0x477F_FF80,
        0x46FF_FE00,
        0x46FF_FF00,
        0xC700_0000,
        0xC6FF_FE00,
        1,
        2,
        127,
        128,
        129,
        255,
        256,
        257,
        0x7FFF,
        0x8000,
        0xFFFF,
        0x1_0000,
        0x7FFF_FFFF,
        0xFFFF_FFFF,
        0xFFFF_FF80,
        0xFFFF_FF7F,
        0xFFFF_8000,
        0xFFFF_7FFF,
    ];
    // The f32 nearest each half-way point of an 8-bit and a 16-bit UNORM, and
    // its neighbours: where a float multiply-add can cross an integer.
    for k in [0u32, 1, 2, 126, 127, 128, 253, 254] {
        let tie = ((2 * k + 1) as f32 / 510.0).to_bits();
        all.extend([tie - 1, tie, tie + 1]);
    }
    for k in [0u32, 1, 255, 256, 32767, 32768, 65533, 65534] {
        let tie = ((2 * k + 1) as f32 / 131_070.0).to_bits();
        all.extend([tie - 1, tie, tie + 1]);
    }
    all
}

// --- encodings -------------------------------------------------------------

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | op << 9 | src0
}

/// `global_store_dword v1, v[data], s[0:1] offset:N` (v1 is 0).
fn global_store(data: u32, offset: u32) -> [u32; 2] {
    [0xDC70_8000 | offset, data << 8 | 1]
}

/// An MTBUF word pair. `rsrc` is the first SGPR of the descriptor.
fn mtbuf(
    op: u32,
    format: u32,
    vdata: u32,
    vaddr: u32,
    rsrc: u32,
    offen: bool,
    idxen: bool,
) -> [u32; 2] {
    [
        0xE800_0000
            | format << 19
            | (op & 7) << 16
            | u32::from(idxen) << 13
            | u32::from(offen) << 12,
        u32::from(crate::gfx10::NULL) << 24
            | (op >> 3 & 1) << 21
            | (rsrc / 4) << 16
            | vdata << 8
            | vaddr,
    ]
}

/// `v1 = 0; v[2..2+n] = s[8..8+n]; tbuffer_store v[2..], v1, s[4:7]`.
fn store_program(code: u8, comps: u32, addressing: (bool, bool)) -> Vec<u32> {
    let mut words = vec![vop1(1, 1, 0x80)];
    for i in 0..comps {
        words.push(vop1(1, 2 + i, 8 + i));
    }
    words.extend(mtbuf(
        4 + comps - 1,
        u32::from(code),
        2,
        1,
        4,
        addressing.0,
        addressing.1,
    ));
    words.push(S_ENDPGM);
    words
}

/// `v1 = 0; tbuffer_load v[2..], v1, s[4:7]; global_store each to OUT`.
fn load_program(code: u8, comps: u32, addressing: (bool, bool)) -> Vec<u32> {
    let mut words = vec![vop1(1, 1, 0x80)];
    words.extend(mtbuf(
        comps - 1,
        u32::from(code),
        2,
        1,
        4,
        addressing.0,
        addressing.1,
    ));
    for i in 0..comps {
        words.extend(global_store(2 + i, 4 * i));
    }
    words.push(S_ENDPGM);
    words
}

const OFFEN: (bool, bool) = (true, false);
const IDXEN: (bool, bool) = (false, true);

fn module(name: &str, words: &[u32]) -> SpirvModule {
    let program = build(words, false);
    let module = emit_compute(&program, &no_io(), 12, [1, 1, 1])
        .unwrap_or_else(|error| panic!("{name}: {error:?}"));
    dump_module(name, &module.words);
    module
}

/// The descriptor: base, `stride` bytes (0 for a raw view), and `records`.
fn vsharp(stride: u32, records: u32) -> [u32; 4] {
    [BUF as u32, (BUF >> 32) as u32 | stride << 16, records, 0]
}

fn put_bytes(mem: &mut BTreeMap<u64, u32>, address: u64, bytes: &[u8]) {
    for (i, byte) in bytes.iter().enumerate() {
        let at = address + i as u64;
        let word = mem.entry(at & !3).or_insert(0);
        let shift = (at & 3) * 8;
        *word = (*word & !(0xFF << shift)) | u32::from(*byte) << shift;
    }
}

fn get_bytes(mem: &BTreeMap<u64, u32>, address: u64, count: usize) -> Vec<u8> {
    (0..count as u64)
        .map(|i| {
            let at = address + i;
            (mem.get(&(at & !3)).copied().unwrap_or(0) >> ((at & 3) * 8)) as u8
        })
        .collect()
}

fn run_push(descriptor: [u32; 4], data: [u32; 4]) -> Vec<u32> {
    let mut push = vec![OUT as u32, (OUT >> 32) as u32, 0, 0];
    push.extend(descriptor);
    push.extend(data);
    push
}

const FILL: u8 = 0xA5;

/// Bytes of one texel holding `fields`, each `bits` wide, little endian.
fn texel_bytes(fmt: Fmt, fields: &[u32]) -> Vec<u8> {
    let mut bytes = vec![0u8; fmt.texel() as usize];
    for (i, field) in fields.iter().enumerate() {
        for bit in 0..fmt.bits {
            let at = i as u32 * fmt.bits + bit;
            if field >> bit & 1 != 0 {
                bytes[(at / 8) as usize] |= 1 << (at % 8);
            }
        }
    }
    bytes
}

fn fields_of(fmt: Fmt, bytes: &[u8]) -> Vec<u32> {
    (0..fmt.comps)
        .map(|i| {
            (0..fmt.bits).fold(0u32, |field, bit| {
                let at = i * fmt.bits + bit;
                field | u32::from(bytes[(at / 8) as usize] >> (at % 8) & 1) << bit
            })
        })
        .collect()
}

fn store_one(
    module: &SpirvModule,
    fmt: Fmt,
    descriptor: [u32; 4],
    at: u64,
    data: [u32; 4],
) -> Vec<u8> {
    let mut mem = BTreeMap::new();
    put_bytes(&mut mem, BUF - 16, &[FILL; 96]);
    eval_spirv(&module.words, &run_push(descriptor, data), &mut mem);
    get_bytes(&mem, at, fmt.texel() as usize)
}

#[test]
fn a_typed_store_writes_the_reference_bytes_for_every_code() {
    let inputs = patterns();
    for fmt in formats() {
        let name = format!("tbuffer_store_code{}", fmt.code);
        let words = store_program(fmt.code, fmt.comps, OFFEN);
        let module = module(&name, &words);
        let text = build(&words, false).blocks[0]
            .insts
            .iter()
            .map(|i| i.machine.text(false))
            .collect::<Vec<_>>();
        assert!(
            text.iter().any(|t| t.contains("tbuffer_store_format")),
            "{text:?}"
        );
        for k in 0..inputs.len() {
            let mut data = [0u32; 4];
            for i in 0..fmt.comps as usize {
                data[i] = inputs[(k + 5 * i) % inputs.len()];
            }
            let fields: Vec<u32> = (0..fmt.comps as usize)
                .map(|i| reference_store(fmt, data[i]))
                .collect();
            let got = store_one(&module, fmt, vsharp(fmt.texel(), 4), BUF, data);
            assert_eq!(
                got,
                texel_bytes(fmt, &fields),
                "code {} {:?} {} bits, inputs {:08x?}",
                fmt.code,
                fmt.class,
                fmt.bits,
                &data[..fmt.comps as usize]
            );
        }
    }
}

#[test]
fn a_typed_store_leaves_the_neighbouring_bytes_alone() {
    // 8- and 16-bit texels are written with a compare-and-swap on the
    // containing dword, so the bytes around them keep their value.
    for code in [1u8, 7, 14, 23, 56] {
        let fmt = formats().into_iter().find(|f| f.code == code).unwrap();
        for index in 0..3u32 {
            let mut mem = BTreeMap::new();
            put_bytes(&mut mem, BUF, &[FILL; 64]);
            // v1 holds the index; the program zeroes it, so patch the word.
            let mut words = store_program(code, fmt.comps, IDXEN);
            words[0] = vop1(1, 1, 128 + index);
            let m = self::module(&format!("tbuffer_neighbours_code{code}_i{index}"), &words);
            let data = [0x3F80_0000u32; 4];
            eval_spirv(&m.words, &run_push(vsharp(fmt.texel(), 3), data), &mut mem);
            let fields: Vec<u32> = (0..fmt.comps as usize)
                .map(|i| reference_store(fmt, data[i]))
                .collect();
            let mut want = vec![FILL; 64];
            let start = (index * fmt.texel()) as usize;
            want[start..start + fmt.texel() as usize].copy_from_slice(&texel_bytes(fmt, &fields));
            assert_eq!(get_bytes(&mem, BUF, 64), want, "code {code} index {index}");
        }
    }
}

#[test]
fn a_typed_load_returns_the_reference_components_for_every_code() {
    let inputs = patterns();
    for fmt in formats() {
        let name = format!("tbuffer_load_code{}", fmt.code);
        let module = module(&name, &load_program(fmt.code, fmt.comps, OFFEN));
        let mut state = 0x9E37_79B9u32 ^ u32::from(fmt.code);
        for k in 0..inputs.len() {
            // Fields from the edge patterns (their low bits) and from a
            // xorshift stream, so every bit position takes both values.
            let fields: Vec<u32> = (0..fmt.comps as usize)
                .map(|i| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    let source = if (k + i) % 3 == 0 {
                        state
                    } else {
                        inputs[(k + 3 * i) % inputs.len()]
                    };
                    source & mask(fmt.bits)
                })
                .collect();
            let mut mem = BTreeMap::new();
            put_bytes(&mut mem, BUF - 16, &[FILL; 96]);
            put_bytes(&mut mem, BUF, &texel_bytes(fmt, &fields));
            eval_spirv(
                &module.words,
                &run_push(vsharp(fmt.texel(), 4), [0; 4]),
                &mut mem,
            );
            let got: Vec<u32> = (0..fmt.comps as u64).map(|i| mem[&(OUT + 4 * i)]).collect();
            let want: Vec<u32> = fields.iter().map(|f| reference_load(fmt, *f)).collect();
            assert_eq!(
                got, want,
                "code {} {:?} {} bits, fields {:08x?}",
                fmt.code, fmt.class, fmt.bits, fields
            );
        }
    }
}

#[test]
fn the_unorm_and_snorm_stores_are_exact_over_every_8_bit_tie() {
    // Every `k / 255` and the f32 on each side of every `(2k + 1) / 510`.
    for code in [1u8, 2] {
        let fmt = formats().into_iter().find(|f| f.code == code).unwrap();
        let module = module(
            &format!("tbuffer_sweep_code{code}"),
            &store_program(code, 1, OFFEN),
        );
        let top = if code == 1 { 255 } else { 127 };
        let step = 2 * top;
        for k in 0..=top {
            let tie = ((2 * k + 1) as f32 / step as f32).to_bits();
            for bits in [
                (k as f32 / top as f32).to_bits(),
                tie - 1,
                tie,
                tie + 1,
                tie | 0x8000_0000,
            ] {
                let got = store_one(&module, fmt, vsharp(1, 4), BUF, [bits, 0, 0, 0]);
                assert_eq!(
                    u32::from(got[0]),
                    reference_store(fmt, bits),
                    "code {code} bits {bits:#010x}"
                );
            }
        }
    }
}

#[test]
fn the_section_6_worked_cases_store_as_stated() {
    let f16 = formats().into_iter().find(|f| f.code == 13).unwrap();
    let module = module("tbuffer_worked_f16", &store_program(13, 1, OFFEN));
    for (input, want) in [
        (0x3F80_1001u32, 0x3C00u32),
        (0x477F_F000, 0x7BFF),
        (0x3F80_0000, 0x3C00),
    ] {
        let got = store_one(&module, f16, vsharp(2, 4), BUF, [input, 0, 0, 0]);
        assert_eq!(
            u32::from(got[0]) | u32::from(got[1]) << 8,
            want,
            "{input:#x}"
        );
    }
    // Infinities, NaN and the signed zero of a source below the smallest
    // subnormal (`0x33000000` is 2^-25).
    for (input, want) in [
        (0x7F80_0000u32, 0x7C00u32),
        (0xFF80_0000, 0xFC00),
        (0x7FC0_0000, 0x7E00),
        (0xFFC0_0001, 0x7E00),
        (0x3300_0000, 0x0000),
        (0xB300_0000, 0x8000),
        (0xC77F_F000, 0xFBFF),
        (0x3380_0000, 0x0001),
    ] {
        let got = store_one(&module, f16, vsharp(2, 4), BUF, [input, 0, 0, 0]);
        assert_eq!(
            u32::from(got[0]) | u32::from(got[1]) << 8,
            want,
            "{input:#x}"
        );
    }
}

#[test]
fn a_missing_or_extra_component_follows_table_31() {
    // A load names more components than the format has: the rest are 0.
    let one = formats().into_iter().find(|f| f.code == 22).unwrap();
    let m = module("tbuffer_load_extra", &load_program(22, 4, OFFEN));
    let mut mem = BTreeMap::new();
    put_bytes(&mut mem, BUF, &0x4048_F5C3u32.to_le_bytes());
    for i in 0..4u64 {
        mem.insert(OUT + 4 * i, 0xDEAD_BEEF);
    }
    eval_spirv(&m.words, &run_push(vsharp(4, 4), [0; 4]), &mut mem);
    let _ = one;
    assert_eq!(
        (0..4u64).map(|i| mem[&(OUT + 4 * i)]).collect::<Vec<_>>(),
        [0x4048_F5C3, 0, 0, 0]
    );
    // A store names more than the format has: the extra VGPRs are ignored.
    let two = formats().into_iter().find(|f| f.code == 23).unwrap();
    let m = module("tbuffer_store_extra", &store_program(23, 4, OFFEN));
    let got = store_one(
        &m,
        two,
        vsharp(4, 4),
        BUF,
        [0x3F80_0000, 0, 0xFFFF_FFFF, 0xFFFF_FFFF],
    );
    assert_eq!(got, texel_bytes(two, &[0xFFFF, 0]));
    // A store names fewer than the format has: the rest store as zero.
    let four = formats().into_iter().find(|f| f.code == 56).unwrap();
    let m = module("tbuffer_store_short", &store_program(56, 2, OFFEN));
    let got = store_one(
        &m,
        four,
        vsharp(4, 4),
        BUF,
        [0x3F80_0000, 0x3F80_0000, 0, 0],
    );
    assert_eq!(got, texel_bytes(four, &[255, 255, 0, 0]));
}

#[test]
fn a_typed_access_is_checked_over_its_whole_texel() {
    let fmt = formats().into_iter().find(|f| f.code == 62).unwrap(); // 32_32_UINT, 8 bytes
    let store = module("tbuffer_bounds_store", &store_program(62, 2, OFFEN));
    let load = module("tbuffer_bounds_load", &load_program(62, 2, OFFEN));
    // A raw view (stride 0) of 7 bytes cannot hold an 8-byte texel; 8 can.
    for (records, inside) in [(7u32, false), (8, true)] {
        let got = store_one(
            &store,
            fmt,
            vsharp(0, records),
            BUF,
            [0x1111_1111, 0x2222_2222, 0, 0],
        );
        let want = if inside {
            vec![0x11, 0x11, 0x11, 0x11, 0x22, 0x22, 0x22, 0x22]
        } else {
            vec![FILL; 8]
        };
        assert_eq!(got, want, "store, raw view of {records} bytes");
        let mut mem = BTreeMap::new();
        put_bytes(&mut mem, BUF, &[0x77; 8]);
        for i in 0..2u64 {
            mem.insert(OUT + 4 * i, 0xDEAD_BEEF);
        }
        eval_spirv(&load.words, &run_push(vsharp(0, records), [0; 4]), &mut mem);
        let want = if inside { 0x7777_7777 } else { 0 };
        assert_eq!(mem[&OUT], want, "load, raw view of {records} bytes");
        assert_eq!(mem[&(OUT + 4)], want, "load, raw view of {records} bytes");
    }
}

#[test]
fn a_typed_access_by_index_uses_the_view_stride_and_record_count() {
    let fmt = formats().into_iter().find(|f| f.code == 56).unwrap(); // 8_8_8_8_UNORM
    for (index, inside) in [(0u32, true), (2, true), (3, false)] {
        let mut words = store_program(56, 4, IDXEN);
        words[0] = vop1(1, 1, 128 + index);
        let m = module(&format!("tbuffer_index{index}"), &words);
        let mut mem = BTreeMap::new();
        put_bytes(&mut mem, BUF, &[FILL; 16]);
        eval_spirv(
            &m.words,
            &run_push(vsharp(4, 3), [0x3F80_0000, 0, 0x3F00_0000, 0xBF80_0000]),
            &mut mem,
        );
        let mut want = vec![FILL; 16];
        if inside {
            let at = (4 * index) as usize;
            want[at..at + 4].copy_from_slice(&texel_bytes(fmt, &[255, 0, 128, 0]));
        }
        assert_eq!(get_bytes(&mem, BUF, 16), want, "index {index}");
    }
}

#[test]
fn a_typed_access_under_a_narrowed_exec_touches_nothing() {
    // v_cmp_gt_u32 vcc, 0, v1 (v1 is 0, so vcc is false) ;
    // s_and_saveexec_b64 s[12:13], vcc : EXEC is empty, so the store writes
    // nothing and the load keeps v2's old value ; s_mov_b64 exec, s[12:13]
    // restores the mask for the readback store.
    let mut words = vec![vop1(1, 1, 0x80), vop1(1, 2, 8), vop1(1, 3, 9)];
    words.push(0x7C00_0000 | 0xC4 << 17 | 1 << 9 | 0x80);
    words.push(0xBE8C_246A);
    words.extend(mtbuf(4, 20, 3, 1, 4, true, false));
    words.extend(mtbuf(0, 20, 2, 1, 4, true, false));
    words.push(0xBEFE_040C);
    words.extend(global_store(2, 0));
    words.push(S_ENDPGM);
    let m = module("tbuffer_exec", &words);
    let mut mem = BTreeMap::new();
    put_bytes(&mut mem, BUF, &[FILL; 8]);
    eval_spirv(
        &m.words,
        &run_push(vsharp(4, 4), [0x1234_5678, 0x1111_1111, 0, 0]),
        &mut mem,
    );
    assert_eq!(
        get_bytes(&mem, BUF, 4),
        vec![FILL; 4],
        "the store is masked"
    );
    assert_eq!(mem[&OUT], 0x1234_5678, "the load keeps the old v2");
}

#[test]
fn an_undecoded_format_code_is_refused_by_name() {
    // 0 is INVALID and 78 up are unnamed (the image-only codes of 128 and up
    // do not fit the 7-bit field; RFC 0012 sections 7.2 and 7.3). Codes
    // 30..=35, 37..=42, and 46..=47 are decoded under Reading M.
    for code in [0u32, 78, 100, 127] {
        for words in [
            store_program(code as u8, 1, OFFEN),
            load_program(code as u8, 1, OFFEN),
        ] {
            let program = build(&words, false);
            assert_eq!(
                compute_refusal(&program, 12),
                "tbuffer format code",
                "code {code}"
            );
        }
    }
}

#[test]
fn tbuffer_d16_format_forms_execute_and_preserve_kept_halves() {
    // All 8 tbuffer_{load,store}_format_d16_{x,xy,xyz,xyzw} opcodes (8..16).
    let f16 = formats().into_iter().find(|f| f.code == 13).unwrap();
    let f16_4 = formats().into_iter().find(|f| f.code == 71).unwrap();
    // Load d16_x into v2 (keeping v2[31:16] = 0xBEEF) and d16_xyz into v[4:5] (keeping v5[31:16] = 0xCAFE).
    let mut words = vec![
        vop1(1, 1, 0x80), // v1 = 0
        0x7E04_02FF,
        0xBEEF_1111, // v2 = 0xBEEF_1111
        0x7E08_02FF,
        0x2222_3333, // v4 = 0x2222_3333
        0x7E0A_02FF,
        0xCAFE_4444, // v5 = 0xCAFE_4444
    ];
    words.extend(mtbuf(8, 13, 2, 1, 4, true, false)); // tbuffer_load_format_d16_x v2, v1, s[4:7], ...
    words.extend(mtbuf(10, 71, 4, 1, 4, true, false)); // tbuffer_load_format_d16_xyz v[4:5], v1, s[4:7], ...
    words.extend(global_store(2, 0));
    words.extend(global_store(4, 4));
    words.extend(global_store(5, 8));
    words.push(S_ENDPGM);
    let m_load = module("tbuffer_d16_load_keep", &words);
    let mut mem = BTreeMap::new();
    // 4 x f16: 0x3C00 (1.0), 0x4000 (2.0), 0x4200 (3.0), 0xC400 (-4.0)
    let raw = [0x3C00u16, 0x4000, 0x4200, 0xC400];
    let bytes: Vec<u8> = raw.iter().flat_map(|h| h.to_le_bytes()).collect();
    put_bytes(&mut mem, BUF, &bytes);
    eval_spirv(&m_load.words, &run_push(vsharp(8, 4), [0; 4]), &mut mem);
    assert_eq!(mem[&OUT], 0xBEEF_3C00);
    assert_eq!(mem[&(OUT + 4)], 0x4000_3C00);
    assert_eq!(mem[&(OUT + 8)], 0xCAFE_4200);
    let _ = (f16, f16_4);

    // Store d16_x, d16_xy, d16_xyz, d16_xyzw into 16_16_16_16_FLOAT (71) and 8_8_8_8_UNORM (56).
    for (op, comps, code, in_words, want) in [
        (
            12u32,
            1usize,
            13u32,
            [0xABCD_3C00u32, 0, 0, 0],
            vec![0x00, 0x3C],
        ),
        (
            13,
            2,
            29,
            [0x4000_3C00, 0, 0, 0],
            vec![0x00, 0x3C, 0x00, 0x40],
        ),
        (
            14,
            3,
            71,
            [0x4000_3C00, 0xDEAD_4200, 0, 0],
            vec![0x00, 0x3C, 0x00, 0x40, 0x00, 0x42, 0x00, 0x00],
        ),
        (
            15,
            4,
            56,
            [0x3800_3C00, 0x0000_3400, 0, 0], // 1.0, 0.5, 0.25, 0.0
            vec![255, 128, 64, 0],
        ),
    ] {
        let mut s_words = vec![vop1(1, 1, 0x80)];
        for i in 0..comps.div_ceil(2) {
            s_words.push(vop1(1, 2 + i as u32, 8 + i as u32));
        }
        s_words.extend(mtbuf(op, code, 2, 1, 4, true, false));
        s_words.push(S_ENDPGM);
        let m_store = module(&format!("tbuffer_d16_store_op{op}"), &s_words);
        let mut mem = BTreeMap::new();
        put_bytes(&mut mem, BUF, &[FILL; 16]);
        eval_spirv(&m_store.words, &run_push(vsharp(0, 16), in_words), &mut mem);
        assert_eq!(get_bytes(&mem, BUF, want.len()), want, "op {op}");
    }
    // Load d16_xy and d16_xyzw overwrite full VGPRs cleanly (including uint saturation).
    let mut words_xyzw = vec![vop1(1, 1, 0x80)];
    words_xyzw.extend(mtbuf(11, 69, 2, 1, 4, true, false)); // 16_16_16_16_UINT
    words_xyzw.extend(global_store(2, 0));
    words_xyzw.extend(global_store(3, 4));
    words_xyzw.push(S_ENDPGM);
    let m_xyzw = module("tbuffer_d16_load_xyzw", &words_xyzw);
    let mut mem = BTreeMap::new();
    put_bytes(
        &mut mem,
        BUF,
        &[0x01, 0x00, 0xFF, 0xFF, 0x34, 0x12, 0x00, 0x80],
    );
    eval_spirv(&m_xyzw.words, &run_push(vsharp(8, 1), [0; 4]), &mut mem);
    assert_eq!(mem[&OUT], 0xFFFF_0001);
    assert_eq!(mem[&(OUT + 4)], 0x8000_1234);

    // 32-bit uint/sint saturation when narrowed by d16_xy.
    let mut words_sat = vec![vop1(1, 1, 0x80)];
    words_sat.extend(mtbuf(9, 63, 2, 1, 4, true, false)); // 32_32_SINT -> d16_xy
    words_sat.extend(global_store(2, 0));
    words_sat.push(S_ENDPGM);
    let m_sat = module("tbuffer_d16_load_sat_sint", &words_sat);
    let mut mem = BTreeMap::new();
    let sat_bytes: Vec<u8> = [100_000i32, -100_000i32]
        .into_iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    put_bytes(&mut mem, BUF, &sat_bytes);
    eval_spirv(&m_sat.words, &run_push(vsharp(8, 1), [0; 4]), &mut mem);
    assert_eq!(mem[&OUT], 0x8000_7FFF);
}

#[test]
fn the_typed_tfe_and_slc_flags_stay_refused() {
    // tfe and slc keep the names the untyped forms use. A real soffset is
    // lowered since #359 (see `mem_sweep`'s tbuffer soffset case), and inline
    // float constants stay refused as "buffer soffset".
    let [w0, w1] = mtbuf(0, 22, 2, 1, 4, true, false);
    let program = build(&[vop1(1, 1, 0x80), w0, w1 | 1 << 23, S_ENDPGM], false);
    assert_eq!(compute_refusal(&program, 12), "buffer tfe");
    let program = build(&[vop1(1, 1, 0x80), w0, w1 | 1 << 22, S_ENDPGM], false);
    assert_eq!(compute_refusal(&program, 12), "buffer slc");
    let w1_float = (w1 & 0x00FF_FFFF) | (242 << 24);
    let program = build(&[vop1(1, 1, 0x80), w0, w1_float, S_ENDPGM], false);
    assert_eq!(compute_refusal(&program, 12), "buffer soffset");
}

#[test]
fn tbuffer_accepts_inline_integer_soffset() {
    let [w0_ld, w1_ld] = mtbuf(0, 20, 2, 1, 4, true, false); // tbuffer_load_format_x v2, v1, s[4:7], ...
    let [w0_st, w1_st] = mtbuf(4, 20, 3, 1, 4, true, false); // tbuffer_store_format_x v3, v1, s[4:7], ...
    let mut words = vec![
        vop1(1, 1, 0x80), // v1 = 0
        vop1(1, 3, 8),    // v3 = push[8]
        w0_st,
        (w1_st & 0x00FF_FFFF) | (144 << 24), // store at soffset = 16
        w0_ld,
        (w1_ld & 0x00FF_FFFF) | (144 << 24), // load at soffset = 16
    ];
    words.extend(global_store(2, 0));
    words.push(S_ENDPGM);
    let mod_tb = module("tbuffer_inline_soffset", &words);
    let mut desc = vsharp(4, 8);
    desc[3] = 3 << 28; // OOB_SELECT 3, stride 4 * 8 records = 32 bytes
    let mut mem = BTreeMap::new();
    put_bytes(&mut mem, BUF, &[FILL; 32]);
    eval_spirv(
        &mod_tb.words,
        &run_push(desc, [0x1234_5678, 0, 0, 0]),
        &mut mem,
    );
    assert_eq!(mem[&(BUF + 16)], 0x1234_5678);
    assert_eq!(mem[&OUT], 0x1234_5678);
}

/// `bin/mubuf/tbuffer.rs`'s rows: format code, component count and source bits.
fn demo_rows() -> Vec<(u8, usize, [u32; 4])> {
    vec![
        (1, 1, [0x3F00_0000, 0, 0, 0]),
        (2, 1, [0xBF00_0000, 0, 0, 0]),
        (18, 2, [300, 7, 0, 0]),
        (13, 1, [0x4049_0FDB, 0, 0, 0]),
        (28, 2, [(-40_000i32) as u32, 5, 0, 0]),
        (22, 1, [0x4049_0FDB, 0, 0, 0]),
        (56, 4, [0x3F80_0000, 0, 0x3F00_0000, 0x4000_0000]),
        (75, 4, [1, 0xFFFF_FFFF, 0x8000_0000, 0x1234_5678]),
        (13, 1, [0x3F80_1001, 0, 0, 0]),
        (13, 1, [0x477F_F000, 0, 0, 0]),
        (13, 1, [0x3F80_0000, 0, 0, 0]),
        (7, 1, [(3.0f32 / 131_070.0).to_bits(), 0, 0, 0]),
        (24, 2, [0xC000_0000, 0x7FC0_0000, 0, 0]),
        (25, 2, [0x4020_0000, 0x4789_B000, 0, 0]),
        (59, 4, [0x4020_0000, 0xC020_0000, 0x4348_0000, 0xC348_0000]),
    ]
}

/// The demo's program, word for word: one `s_load` of the V#, then per row a
/// typed store and a typed load of the same texel and a global store of each
/// loaded component.
fn demo_program(rows: &[(u8, usize, [u32; 4])]) -> Vec<u32> {
    let mut words = vec![0xF408_0200, 0xFA00_0000, 0x7E00_0280];
    for (index, (code, comps, source)) in rows.iter().enumerate() {
        let comps = *comps as u32;
        words.extend([0x7E00_02FF | 1 << 17, index as u32 * 16]);
        for i in 0..comps {
            words.extend([0x7E00_02FF | (10 + i) << 17, source[i as usize]]);
        }
        words.extend(mtbuf(
            4 + comps - 1,
            u32::from(*code),
            10,
            1,
            8,
            true,
            false,
        ));
        words.extend(mtbuf(comps - 1, u32::from(*code), 20, 1, 8, true, false));
        for i in 0..comps {
            words.extend([
                0xDC70_8000 | (index as u32 * 16 + 4 * i),
                0x0002_0000 | (20 + i) << 8,
            ]);
        }
    }
    words.push(S_ENDPGM);
    words
}

#[test]
fn the_demo_program_stores_and_loads_back_the_reference_rows() {
    // The same words as the `mubuf --tbuffer` demo: its V# is raw (stride 0) over a
    // 16-byte slot per row, and its table starts filled with 0xA5.
    const DESCRIPTOR: u64 = 0x0000_0003_0000_0000;
    let rows = demo_rows();
    let m = module("tbuffer_demo", &demo_program(&rows));
    let table = rows.len() * 16;
    let mut mem = BTreeMap::new();
    put_bytes(&mut mem, BUF, &vec![FILL; table]);
    for (i, word) in [BUF as u32, (BUF >> 32) as u32, table as u32, 0]
        .into_iter()
        .enumerate()
    {
        mem.insert(DESCRIPTOR + 4 * i as u64, word);
    }
    let push = [
        DESCRIPTOR as u32,
        (DESCRIPTOR >> 32) as u32,
        OUT as u32,
        (OUT >> 32) as u32,
    ];
    eval_spirv(&m.words, &push, &mut mem);
    let mut want_table = vec![FILL; table];
    for (index, (code, comps, source)) in rows.iter().enumerate() {
        let fmt = formats().into_iter().find(|f| f.code == *code).unwrap();
        let fields: Vec<u32> = (0..*comps)
            .map(|i| reference_store(fmt, source[i]))
            .collect();
        let bytes = texel_bytes(
            Fmt {
                comps: *comps as u32,
                ..fmt
            },
            &fields,
        );
        want_table[index * 16..index * 16 + bytes.len()].copy_from_slice(&bytes);
        for (i, field) in fields.iter().enumerate() {
            assert_eq!(
                mem[&(OUT + (index as u64 * 16) + 4 * i as u64)],
                reference_load(fmt, *field),
                "row {index} code {code} component {i}"
            );
        }
    }
    assert_eq!(get_bytes(&mem, BUF, table), want_table);
}

#[test]
fn buffer_d16_format_and_subword_forms_execute_and_preserve_kept_halves() {
    let mubuf = |op: u32, vdata: u32, vaddr: u32, offen: bool, idxen: bool| -> [u32; 2] {
        [
            0xE000_0000 | (op << 18) | (u32::from(idxen) << 13) | (u32::from(offen) << 12),
            u32::from(crate::gfx10::NULL) << 24 | (1 << 16) | (vdata << 8) | vaddr,
        ]
    };
    // Subword d16 loads: ubyte, ubyte_hi, sbyte, sbyte_hi, short, short_hi.
    for (op, high, init_v2, mem_bytes, want) in [
        (
            0x20u32,
            false,
            0xBEEF_DEADu32,
            [0xF5u8, 0, 0, 0],
            0xBEEF_00F5u32,
        ),
        (0x21, true, 0xDEAD_1234, [0xF5, 0, 0, 0], 0x00F5_1234),
        (0x22, false, 0xCAFE_1111, [0xFB, 0, 0, 0], 0xCAFE_FFFB),
        (0x23, true, 0x1111_2222, [0xFB, 0, 0, 0], 0xFFFB_2222),
        (0x24, false, 0xAAAA_5555, [0x34, 0x12, 0, 0], 0xAAAA_1234),
        (0x25, true, 0x5555_BBBB, [0x34, 0x12, 0, 0], 0x1234_BBBB),
    ] {
        let mut words = vec![vop1(1, 1, 0x80), 0x7E04_02FF, init_v2];
        words.extend(mubuf(op, 2, 1, true, false));
        words.extend(global_store(2, 0));
        words.push(S_ENDPGM);
        let m = module(&format!("mubuf_subword_d16_op{op:#x}"), &words);
        let mut mem = BTreeMap::new();
        put_bytes(&mut mem, BUF, &mem_bytes);
        eval_spirv(&m.words, &run_push(vsharp(0, 4), [0; 4]), &mut mem);
        assert_eq!(mem[&OUT], want, "op {op:#x} high {high}");
    }
    // Uninitialized destination VGPR still emits cleanly with OpUndef kept half.
    for op in [0x20u32, 0x26, 0x80] {
        let mut words = vec![vop1(1, 1, 0x80)];
        words.extend(mubuf(op, 2, 1, true, false));
        words.extend(global_store(2, 0));
        words.push(S_ENDPGM);
        let m = module(&format!("mubuf_d16_uninit_op{op:#x}"), &words);
        let mut mem = BTreeMap::new();
        put_bytes(&mut mem, BUF, &[0x00, 0x3C, 0, 0]);
        let mut desc = vsharp(0, 4);
        desc[3] = 13 << 12 | 0xFAC; // 16_FLOAT
        eval_spirv(&m.words, &run_push(desc, [0; 4]), &mut mem);
        let loaded = mem[&OUT];
        if op == 0x26 {
            assert_eq!(loaded >> 16, 0x3C00);
        } else if op == 0x80 {
            assert_eq!(loaded & 0xFFFF, 0x3C00);
        } else {
            assert_eq!(loaded & 0xFFFF, 0);
        }
    }
    // Subword d16_hi stores: buffer_store_byte_d16_hi (0x19) and buffer_store_short_d16_hi (0x1B).
    for (op, val, want) in [
        (0x19u32, 0x00AB_FFFFu32, [0xAB, FILL, FILL, FILL]),
        (0x1B, 0x1234_FFFF, [0x34, 0x12, FILL, FILL]),
    ] {
        let mut words = vec![vop1(1, 1, 0x80), vop1(1, 2, 8)];
        words.extend(mubuf(op, 2, 1, true, false));
        words.push(S_ENDPGM);
        let m = module(&format!("mubuf_store_d16_hi_op{op:#x}"), &words);
        let mut mem = BTreeMap::new();
        put_bytes(&mut mem, BUF, &[FILL; 4]);
        eval_spirv(&m.words, &run_push(vsharp(0, 4), [val, 0, 0, 0]), &mut mem);
        assert_eq!(get_bytes(&mem, BUF, 4), want, "store op {op:#x}");
    }
    // Format d16_hi_x load (0x26) and store (0x27) plus d16_{x,xy,xyz,xyzw} (0x80..=0x87).
    let mut words = vec![vop1(1, 1, 0x80), 0x7E04_02FF, 0xCAFE_1234];
    words.extend(mubuf(0x26, 2, 1, true, false)); // buffer_load_format_d16_hi_x
    words.extend(global_store(2, 0));
    words.push(S_ENDPGM);
    let m_hix = module("mubuf_format_d16_hi_x_load", &words);
    let mut mem = BTreeMap::new();
    put_bytes(&mut mem, BUF, &[0x00, 0x3C]); // 1.0h
    let mut desc = vsharp(2, 2);
    desc[3] = 13 << 12 | 0xFAC;
    eval_spirv(&m_hix.words, &run_push(desc, [0; 4]), &mut mem);
    assert_eq!(mem[&OUT], 0x3C00_1234);

    // OOB with DST_SEL SEL_1 on d16_hi_x yields 0x3C00 (float) or 1 (uint), while unbound yields 0.
    for (desc_w3, want_hi) in [
        (13 << 12 | 0x201, 0x3C00u32),   // 16_FLOAT, DST_SEL_X=1, OOB -> 1.0h
        (11 << 12 | 0x201, 1),           // 16_UINT, DST_SEL_X=1, OOB -> 1
        (0, 0),                          // FORMAT == 0 unbound -> 0
        (3 << 30 | 13 << 12 | 0x201, 0), // TYPE != 0 unbound -> 0
    ] {
        let mut mem = BTreeMap::new();
        let mut d = vsharp(2, 0); // NUM_RECORDS = 0 -> OOB
        d[3] = desc_w3;
        eval_spirv(&m_hix.words, &run_push(d, [0; 4]), &mut mem);
        assert_eq!(mem[&OUT], (want_hi << 16) | 0x1234, "w3 {desc_w3:#x}");
    }

    // buffer_store_format_d16_hi_x (0x27) stores v2[31:16].
    let mut words = vec![vop1(1, 1, 0x80), vop1(1, 2, 8)];
    words.extend(mubuf(0x27, 2, 1, true, false));
    words.push(S_ENDPGM);
    let m_store_hix = module("mubuf_format_d16_hi_x_store", &words);
    let mut mem = BTreeMap::new();
    put_bytes(&mut mem, BUF, &[FILL; 4]);
    let mut d = vsharp(2, 2);
    d[3] = 13 << 12 | 0xFAC;
    eval_spirv(
        &m_store_hix.words,
        &run_push(d, [0x4000_FFFF, 0, 0, 0]),
        &mut mem,
    );
    assert_eq!(get_bytes(&mem, BUF, 4), [0x00, 0x40, FILL, FILL]);

    // Narrowed EXEC preserves whole dword on d16_x load.
    let mut exec_words = vec![
        vop1(1, 1, 0x80),
        0x7E04_02FF,
        0xCAFE_1234,
        0x7C00_0000 | 0xC4 << 17 | 1 << 9 | 0x80, // v_cmp_gt_u32 vcc, 0, v1 (false)
        0xBE8C_246A,                              // s_and_saveexec_b64 s[12:13], vcc
    ];
    exec_words.extend(mubuf(0x80, 2, 1, true, false)); // buffer_load_format_d16_x
    exec_words.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    exec_words.extend(global_store(2, 0));
    exec_words.push(S_ENDPGM);
    let m_exec = module("mubuf_format_d16_exec", &exec_words);
    let mut mem = BTreeMap::new();
    put_bytes(&mut mem, BUF, &[0x00, 0x3C]);
    eval_spirv(&m_exec.words, &run_push(d, [0; 4]), &mut mem);
    assert_eq!(mem[&OUT], 0xCAFE_1234);
}

#[derive(Clone, Copy, Debug)]
struct PackedFmt {
    code: u8,
    class: Class,
    comps: u32,
    widths: [u32; 4],
    shifts: [u32; 4],
}

fn packed_formats() -> Vec<PackedFmt> {
    use Class::*;
    vec![
        PackedFmt {
            code: 30,
            class: Unorm,
            comps: 3,
            widths: [11, 11, 10, 0],
            shifts: [0, 11, 22, 0],
        },
        PackedFmt {
            code: 31,
            class: Snorm,
            comps: 3,
            widths: [11, 11, 10, 0],
            shifts: [0, 11, 22, 0],
        },
        PackedFmt {
            code: 32,
            class: Uscaled,
            comps: 3,
            widths: [11, 11, 10, 0],
            shifts: [0, 11, 22, 0],
        },
        PackedFmt {
            code: 33,
            class: Sscaled,
            comps: 3,
            widths: [11, 11, 10, 0],
            shifts: [0, 11, 22, 0],
        },
        PackedFmt {
            code: 34,
            class: Uint,
            comps: 3,
            widths: [11, 11, 10, 0],
            shifts: [0, 11, 22, 0],
        },
        PackedFmt {
            code: 35,
            class: Sint,
            comps: 3,
            widths: [11, 11, 10, 0],
            shifts: [0, 11, 22, 0],
        },
        PackedFmt {
            code: 36,
            class: Float,
            comps: 3,
            widths: [11, 11, 10, 0],
            shifts: [0, 11, 22, 0],
        },
        PackedFmt {
            code: 37,
            class: Unorm,
            comps: 3,
            widths: [10, 11, 11, 0],
            shifts: [0, 10, 21, 0],
        },
        PackedFmt {
            code: 38,
            class: Snorm,
            comps: 3,
            widths: [10, 11, 11, 0],
            shifts: [0, 10, 21, 0],
        },
        PackedFmt {
            code: 39,
            class: Uscaled,
            comps: 3,
            widths: [10, 11, 11, 0],
            shifts: [0, 10, 21, 0],
        },
        PackedFmt {
            code: 40,
            class: Sscaled,
            comps: 3,
            widths: [10, 11, 11, 0],
            shifts: [0, 10, 21, 0],
        },
        PackedFmt {
            code: 41,
            class: Uint,
            comps: 3,
            widths: [10, 11, 11, 0],
            shifts: [0, 10, 21, 0],
        },
        PackedFmt {
            code: 42,
            class: Sint,
            comps: 3,
            widths: [10, 11, 11, 0],
            shifts: [0, 10, 21, 0],
        },
        PackedFmt {
            code: 43,
            class: Float,
            comps: 3,
            widths: [10, 11, 11, 0],
            shifts: [0, 10, 21, 0],
        },
        PackedFmt {
            code: 44,
            class: Unorm,
            comps: 4,
            widths: [2, 10, 10, 10],
            shifts: [0, 2, 12, 22],
        },
        PackedFmt {
            code: 45,
            class: Snorm,
            comps: 4,
            widths: [2, 10, 10, 10],
            shifts: [0, 2, 12, 22],
        },
        PackedFmt {
            code: 46,
            class: Uscaled,
            comps: 4,
            widths: [2, 10, 10, 10],
            shifts: [0, 2, 12, 22],
        },
        PackedFmt {
            code: 47,
            class: Sscaled,
            comps: 4,
            widths: [2, 10, 10, 10],
            shifts: [0, 2, 12, 22],
        },
        PackedFmt {
            code: 48,
            class: Uint,
            comps: 4,
            widths: [2, 10, 10, 10],
            shifts: [0, 2, 12, 22],
        },
        PackedFmt {
            code: 49,
            class: Sint,
            comps: 4,
            widths: [2, 10, 10, 10],
            shifts: [0, 2, 12, 22],
        },
        PackedFmt {
            code: 50,
            class: Unorm,
            comps: 4,
            widths: [10, 10, 10, 2],
            shifts: [0, 10, 20, 30],
        },
        PackedFmt {
            code: 51,
            class: Snorm,
            comps: 4,
            widths: [10, 10, 10, 2],
            shifts: [0, 10, 20, 30],
        },
        PackedFmt {
            code: 52,
            class: Uscaled,
            comps: 4,
            widths: [10, 10, 10, 2],
            shifts: [0, 10, 20, 30],
        },
        PackedFmt {
            code: 53,
            class: Sscaled,
            comps: 4,
            widths: [10, 10, 10, 2],
            shifts: [0, 10, 20, 30],
        },
        PackedFmt {
            code: 54,
            class: Uint,
            comps: 4,
            widths: [10, 10, 10, 2],
            shifts: [0, 10, 20, 30],
        },
        PackedFmt {
            code: 55,
            class: Sint,
            comps: 4,
            widths: [10, 10, 10, 2],
            shifts: [0, 10, 20, 30],
        },
    ]
}

fn small_float_value(raw: u32, bits: u32) -> f64 {
    let m_bits = bits - 5;
    let e = (raw >> m_bits) & 0x1F;
    let m = raw & ((1 << m_bits) - 1);
    if e == 0 {
        f64::from(m) * 2f64.powi(-14 - m_bits as i32)
    } else {
        f64::from((1 << m_bits) + m) * 2f64.powi(e as i32 - 15 - m_bits as i32)
    }
}

fn small_float_toward_zero(src: u32, bits: u32) -> u32 {
    let x = f32::from_bits(src);
    if x.is_nan() {
        return if bits == 11 { 0x7E0 } else { 0x3F0 };
    }
    if (src >> 31) != 0 {
        return 0;
    }
    if x.is_infinite() {
        return if bits == 11 { 0x7C0 } else { 0x3E0 };
    }
    let mag = f64::from(x);
    let max_finite = if bits == 11 { 0x7BF } else { 0x3DF };
    let (mut low, mut high) = (0u32, max_finite);
    while low < high {
        let mid = (low + high).div_ceil(2);
        if small_float_value(mid, bits) <= mag {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    low
}

fn reference_store_bits(class: Class, bits: u32, src: u32) -> u32 {
    if class == Class::Float && (bits == 10 || bits == 11) {
        return small_float_toward_zero(src, bits);
    }
    reference_store(
        Fmt {
            code: 0,
            class,
            bits,
            comps: 1,
        },
        src,
    )
}

fn reference_load_bits(class: Class, bits: u32, field: u32) -> u32 {
    if class == Class::Float && (bits == 10 || bits == 11) {
        let m_bits = bits - 5;
        let e = (field >> m_bits) & 0x1F;
        let m = field & ((1 << m_bits) - 1);
        if e == 31 {
            return if m == 0 { 0x7F80_0000 } else { 0x7FC0_0000 };
        }
        return (small_float_value(field, bits) as f32).to_bits();
    }
    reference_load(
        Fmt {
            code: 0,
            class,
            bits,
            comps: 1,
        },
        field,
    )
}

fn mubuf_format(op: u32, vdata: u32, vaddr: u32, rsrc: u32, offen: bool, idxen: bool) -> [u32; 2] {
    [
        0xE000_0000 | (op << 18) | (u32::from(idxen) << 13) | (u32::from(offen) << 12),
        u32::from(crate::gfx10::NULL) << 24 | ((rsrc / 4) << 16) | (vdata << 8) | vaddr,
    ]
}

fn runtime_load_program(comps: u32, addressing: (bool, bool)) -> Vec<u32> {
    let mut words = vec![vop1(1, 1, 0x80)];
    words.extend(mubuf_format(comps - 1, 2, 1, 4, addressing.0, addressing.1));
    for i in 0..comps {
        words.extend(global_store(2 + i, 4 * i));
    }
    words.push(S_ENDPGM);
    words
}

fn runtime_store_program(comps: u32, addressing: (bool, bool)) -> Vec<u32> {
    let mut words = vec![vop1(1, 1, 0x80)];
    for i in 0..comps {
        words.push(vop1(1, 2 + i, 8 + i));
    }
    words.extend(mubuf_format(
        4 + comps - 1,
        2,
        1,
        4,
        addressing.0,
        addressing.1,
    ));
    words.push(S_ENDPGM);
    words
}

#[test]
fn packed_format_codes_decode_and_encode_exact_reading_m_across_tbuffer_and_runtime() {
    let inputs = patterns();
    let rt_load3 = module("rt_load_3", &runtime_load_program(3, OFFEN));
    let rt_load4 = module("rt_load_4", &runtime_load_program(4, OFFEN));
    let rt_store3 = module("rt_store_3", &runtime_store_program(3, OFFEN));
    let rt_store4 = module("rt_store_4", &runtime_store_program(4, OFFEN));

    for pf in packed_formats() {
        let tb_load = module(
            &format!("tbuffer_packed_load_{}", pf.code),
            &load_program(pf.code, pf.comps, OFFEN),
        );
        let tb_store = module(
            &format!("tbuffer_packed_store_{}", pf.code),
            &store_program(pf.code, pf.comps, OFFEN),
        );
        let r_load = if pf.comps == 3 { &rt_load3 } else { &rt_load4 };
        let r_store = if pf.comps == 3 {
            &rt_store3
        } else {
            &rt_store4
        };

        let mut rt_desc = vsharp(4, 4);
        rt_desc[3] = u32::from(pf.code) << 12 | 0xFAC;

        // Store sweep: compare both static tbuffer_store and runtime buffer_store_format.
        for k in 0..inputs.len() {
            let mut data = [0u32; 4];
            for i in 0..pf.comps as usize {
                data[i] = inputs[(k + 5 * i) % inputs.len()];
            }
            let mut want_word = 0u32;
            for i in 0..pf.comps as usize {
                let f = reference_store_bits(pf.class, pf.widths[i], data[i]);
                want_word |= (f & mask(pf.widths[i])) << pf.shifts[i];
            }
            let want_bytes = want_word.to_le_bytes().to_vec();
            for (tag, mod_ref, desc) in [
                ("tbuffer", &tb_store, vsharp(4, 4)),
                ("runtime", r_store, rt_desc),
            ] {
                let mut mem = BTreeMap::new();
                put_bytes(&mut mem, BUF - 16, &[FILL; 64]);
                eval_spirv(&mod_ref.words, &run_push(desc, data), &mut mem);
                assert_eq!(
                    get_bytes(&mem, BUF, 4),
                    want_bytes,
                    "{tag} store packed code {} data {:08x?}",
                    pf.code,
                    data
                );
            }
        }

        // Load sweep: compare both static tbuffer_load and runtime buffer_load_format.
        let mut state = 0x5A17_3C9Du32 ^ u32::from(pf.code);
        for k in 0..inputs.len() {
            let mut raw_word = 0u32;
            let mut want = Vec::with_capacity(pf.comps as usize);
            for i in 0..pf.comps as usize {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let src = if (k + i) % 3 == 0 {
                    state
                } else {
                    inputs[(k + 3 * i) % inputs.len()]
                };
                let field = src & mask(pf.widths[i]);
                raw_word |= field << pf.shifts[i];
                want.push(reference_load_bits(pf.class, pf.widths[i], field));
            }
            for (tag, mod_ref, desc) in [
                ("tbuffer", &tb_load, vsharp(4, 4)),
                ("runtime", r_load, rt_desc),
            ] {
                let mut mem = BTreeMap::new();
                put_bytes(&mut mem, BUF, &raw_word.to_le_bytes());
                eval_spirv(&mod_ref.words, &run_push(desc, [0; 4]), &mut mem);
                let got: Vec<u32> = (0..pf.comps as u64).map(|i| mem[&(OUT + 4 * i)]).collect();
                assert_eq!(
                    got, want,
                    "{tag} load packed code {} raw {raw_word:#010x}",
                    pf.code
                );
            }
        }
    }
}

#[test]
fn runtime_format_covers_all_51_equal_width_codes() {
    let rt_loads: Vec<SpirvModule> = (1..=4u32)
        .map(|c| module(&format!("rt_eq_load_{c}"), &runtime_load_program(c, OFFEN)))
        .collect();
    let rt_stores: Vec<SpirvModule> = (1..=4u32)
        .map(|c| {
            module(
                &format!("rt_eq_store_{c}"),
                &runtime_store_program(c, OFFEN),
            )
        })
        .collect();

    let inputs = patterns();
    for fmt in formats() {
        let mut desc = vsharp(fmt.texel(), 4);
        desc[3] = u32::from(fmt.code) << 12 | 0xFAC;
        let load_m = &rt_loads[fmt.comps as usize - 1];
        let store_m = &rt_stores[fmt.comps as usize - 1];

        for k in (0..inputs.len()).step_by(3) {
            let mut data = [0u32; 4];
            let mut fields = Vec::with_capacity(fmt.comps as usize);
            for i in 0..fmt.comps as usize {
                data[i] = inputs[(k + 5 * i) % inputs.len()];
                fields.push(reference_store(fmt, data[i]));
            }
            let got_bytes = store_one(store_m, fmt, desc, BUF, data);
            assert_eq!(
                got_bytes,
                texel_bytes(fmt, &fields),
                "runtime store code {}",
                fmt.code
            );

            let mut mem = BTreeMap::new();
            put_bytes(&mut mem, BUF, &texel_bytes(fmt, &fields));
            eval_spirv(&load_m.words, &run_push(desc, [0; 4]), &mut mem);
            let got: Vec<u32> = (0..fmt.comps as u64).map(|i| mem[&(OUT + 4 * i)]).collect();
            let want: Vec<u32> = fields.iter().map(|f| reference_load(fmt, *f)).collect();
            assert_eq!(got, want, "runtime load code {}", fmt.code);
        }
    }
}

#[test]
fn runtime_format_separates_unbound_from_oob_and_applies_dst_sel() {
    let load4 = module("rt_dstsel_load4", &runtime_load_program(4, OFFEN));
    let store4 = module("rt_dstsel_store4", &runtime_store_program(4, OFFEN));

    // In-bounds load with swapped DST_SEL (BGRA = 6,5,4,7 -> 0xE5E / 6 | 5<<3 | 4<<6 | 7<<9) and 0/1 constants.
    let mut mem = BTreeMap::new();
    put_bytes(&mut mem, BUF, &[10, 20, 30, 40]);
    let mut desc = vsharp(4, 2);
    // Code 60 = 8_8_8_8_UINT; DST_SEL = (B, G, 0, 1) -> 6 | (5<<3) | (0<<6) | (1<<9) = 0x22E
    desc[3] = 60 << 12 | 6 | (5 << 3) | (0 << 6) | (1 << 9);
    eval_spirv(&load4.words, &run_push(desc, [0; 4]), &mut mem);
    assert_eq!(
        (0..4u64).map(|i| mem[&(OUT + 4 * i)]).collect::<Vec<_>>(),
        [30, 20, 0, 1]
    );

    // Out-of-bounds (NUM_RECORDS = 0, OOB_SELECT 0..=3) on bound resource:
    // DST_SEL = (0, 1, X, 1) -> float format gives (0, 1.0f, 0, 1.0f), uint gives (0, 1, 0, 1).
    let sel_01x1 = 0 | (1 << 3) | (4 << 6) | (1 << 9);
    for oob_sel in 0..=3u32 {
        for (code, one_bits) in [(56u32, 0x3F80_0000u32), (60, 1)] {
            let mut mem = BTreeMap::new();
            let mut oob_desc = vsharp(4, 0);
            oob_desc[3] = (oob_sel << 28) | (code << 12) | sel_01x1;
            eval_spirv(&load4.words, &run_push(oob_desc, [0; 4]), &mut mem);
            assert_eq!(
                (0..4u64).map(|i| mem[&(OUT + 4 * i)]).collect::<Vec<_>>(),
                [0, one_bits, 0, one_bits],
                "oob_sel {oob_sel} code {code}"
            );
        }
    }

    // Unbound resources: all-zero, FORMAT == 0 (even with DST_SEL = SEL_1),
    // invalid codes (78, 127), and TYPE != 0.
    // Every unbound case must return (0, 0, 0, 0) and drop stores!
    let sel_1111 = 1 | (1 << 3) | (1 << 6) | (1 << 9);
    let mut unbound_descs = vec![[0u32; 4]];
    for code in [0u32, 78, 127] {
        let mut d = vsharp(4, 4);
        d[3] = (code << 12) | sel_1111;
        unbound_descs.push(d);
    }
    for ty in 1..=3u32 {
        let mut d = vsharp(4, 4);
        d[3] = (ty << 30) | (56 << 12) | sel_1111;
        unbound_descs.push(d);
    }
    for d in unbound_descs {
        let mut mem = BTreeMap::new();
        for i in 0..4u64 {
            mem.insert(OUT + 4 * i, 0xDEAD_BEEF);
        }
        eval_spirv(&load4.words, &run_push(d, [0; 4]), &mut mem);
        assert_eq!(
            (0..4u64).map(|i| mem[&(OUT + 4 * i)]).collect::<Vec<_>>(),
            [0, 0, 0, 0],
            "unbound load {d:08x?}"
        );
        let mut mem_s = BTreeMap::new();
        put_bytes(&mut mem_s, BUF, &[FILL; 8]);
        eval_spirv(&store4.words, &run_push(d, [0x1122_3344; 4]), &mut mem_s);
        assert_eq!(
            get_bytes(&mem_s, BUF, 4),
            vec![FILL; 4],
            "unbound store {d:08x?}"
        );
    }

    // Dynamic runtime store applies 4-channel DST_SEL swizzle (BGRA, 0/1/X/Y, XY01).
    let mut bgra = vsharp(4, 4);
    bgra[3] = (60 << 12) | (6 | (5 << 3) | (4 << 6) | (7 << 9)); // BGRA
    let mut mem = BTreeMap::new();
    put_bytes(&mut mem, BUF, &[FILL; 4]);
    eval_spirv(&store4.words, &run_push(bgra, [1, 2, 3, 4]), &mut mem);
    assert_eq!(get_bytes(&mem, BUF, 4), vec![3, 2, 1, 4]);

    let mut const_swiz = vsharp(4, 4);
    const_swiz[3] = (60 << 12) | (0 | (1 << 3) | (4 << 6) | (5 << 9)); // 0, 1, X, Y
    let mut mem = BTreeMap::new();
    put_bytes(&mut mem, BUF, &[FILL; 4]);
    eval_spirv(
        &store4.words,
        &run_push(const_swiz, [7, 8, 9, 10]),
        &mut mem,
    );
    assert_eq!(get_bytes(&mem, BUF, 4), vec![0, 1, 7, 8]);

    let mut id_xyz1 = vsharp(2, 4);
    id_xyz1[3] = (18 << 12) | (4 | (5 << 3) | (0 << 6) | (1 << 9)); // 8_8_UINT with XY01
    let mut mem = BTreeMap::new();
    put_bytes(&mut mem, BUF, &[FILL; 4]);
    eval_spirv(&store4.words, &run_push(id_xyz1, [9, 8, 7, 6]), &mut mem);
    assert_eq!(get_bytes(&mem, BUF, 4), vec![9, 8, FILL, FILL]);
}

#[test]
fn runtime_format_add_tid_and_swizzle_match_rdna2_section_8_1_5() {
    // Program using idxen=true (v1 = base index), runtime store then load across lanes.
    // v1 = v0 (base index, 0), s[4:7] = V#, s[0:1] = OUT.
    // Store [lane_id + 10] via buffer_store_format_x, then load back and write OUT[4*lane].
    let mut words = vec![
        vop1(1, 1, 0x80), // v1 = 0 (vindex)
        0x7E04_0280,      // v2 = 0
        0x4A04_008A,      // v_add_nc_u32 v2, 10, v0 (v0 = ThreadIdInGroup(0) = lane)
    ];
    words.extend(mubuf_format(4, 2, 1, 4, false, true)); // buffer_store_format_x v2, v1, s[4:7] idxen
    words.extend(mubuf_format(0, 3, 1, 4, false, true)); // buffer_load_format_x v3, v1, s[4:7] idxen
    // v4 = lane * 4: v_lshlrev_b32 v4, 2, v0 -> 0x3408_0082
    words.push(0x3408_0082);
    // global_store_dword v4, v3, s[0:1]
    words.push(0xDC70_8000);
    words.push(0x0000_0304);
    words.push(S_ENDPGM);

    for wave64 in [false, true] {
        let lanes = if wave64 { 64 } else { 32 };
        let program = build(&words, wave64);
        let v0 = program
            .inputs
            .iter()
            .find(|(reg, _)| *reg == Reg::V(0))
            .expect("v0 input")
            .1;
        let io = Io {
            inputs: vec![(v0, Input::ThreadIdInGroup(0))],
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        let mod_tid = emit_compute(&program, &io, 8, [lanes, 1, 1]).expect("emit");
        dump_module(&format!("rt_add_tid_w{lanes}"), &mod_tid.words);

        let mut desc = vsharp(4, lanes);
        desc[3] = (1 << 23) | (20 << 12) | 0xFAC; // ADD_TID_ENABLE=1, 32_UINT, XYZW
        let mut push = vec![OUT as u32, (OUT >> 32) as u32, 0, 0];
        push.extend(desc);

        let mut mem = BTreeMap::new();
        put_bytes(&mut mem, BUF, &vec![FILL; lanes as usize * 4]);
        eval_spirv_wave(&mod_tid.words, &push, lanes as usize, &mut mem);
        for l in 0..lanes {
            assert_eq!(
                mem[&(BUF + 4 * u64::from(l))],
                10 + l,
                "buf w{lanes} lane {l}"
            );
            assert_eq!(
                mem[&(OUT + 4 * u64::from(l))],
                10 + l,
                "out w{lanes} lane {l}"
            );
        }
    }

    // Swizzled addressing (§8.1.5): stride=16, INDEX_STRIDE=0 (index_stride=8),
    // element_size=4, index = 9 (msb=1, lsb=1), in_elem_offset = 4 (msb=1, lsb=0).
    // Expected swizzle byte offset = (1 * 16 + 1 * 4) * 8 + 1 * 4 + 0 = 164.
    let mut swiz_words = vec![
        vop1(1, 1, 128 + 9), // v1 = 9 (vindex)
        vop1(1, 2, 128 + 4), // v2 = 4 (voffset)
        vop1(1, 3, 8),       // v3 = s8 (value)
    ];
    swiz_words.extend(mubuf_format(4, 3, 1, 4, true, true)); // buffer_store_format_x v3, v[1:2], s[4:7] idxen offen
    swiz_words.extend(mubuf_format(0, 4, 1, 4, true, true)); // buffer_load_format_x v4, v[1:2], s[4:7] idxen offen
    swiz_words.push(vop1(1, 1, 0x80)); // v1 = 0 for global_store
    swiz_words.extend(global_store(4, 0));
    swiz_words.push(S_ENDPGM);
    let mod_swiz = module("rt_swizzle", &swiz_words);

    let mut desc = vsharp(16, 16);
    desc[1] |= 1 << 31; // SWIZZLE_ENABLE = 1
    desc[3] = (0 << 21) | (20 << 12) | 0xFAC; // INDEX_STRIDE=0 (8), 32_UINT
    let mut mem = BTreeMap::new();
    put_bytes(&mut mem, BUF, &[FILL; 256]);
    eval_spirv(
        &mod_swiz.words,
        &run_push(desc, [0xCAFE_BABE, 0, 0, 0]),
        &mut mem,
    );
    assert_eq!(mem[&(BUF + 164)], 0xCAFE_BABE);
    assert_eq!(mem[&OUT], 0xCAFE_BABE);
    // Linear offset (9 * 16 + 4 = 148) must remain untouched.
    assert_eq!(mem[&(BUF + 148)], 0xA5A5_A5A5);
}

#[test]
fn the_runtime_format_demo_program_matches_a_model() {
    // Same hand-encoded machine words as `bin/mubuf/tbuffer.rs` (`mubuf --tbuffer`).
    let v_mov_literal = |dst: u32, value: u32| -> [u32; 2] { [0x7E00_02FF | dst << 17, value] };
    let s_load_x4 =
        |dst: u32, offset: u32| -> [u32; 2] { [0xF408_0000 | (dst << 6), 0xFA00_0000 | offset] };
    let g_store =
        |data: u32, offset: u32| -> [u32; 2] { [0xDC70_8000 | offset, 0x0002_0000 | data << 8] };

    const ONE: u32 = 0x3F80_0000;
    const HALF: u32 = 0x3F00_0000;
    let mut words = vec![0x7E00_0280u32];
    let load_desc_and_addr = |words: &mut Vec<u32>, desc_index: u32, byte_off: u32| {
        words.extend(s_load_x4(8, desc_index * 16));
        words.extend([0x870B_FF0B, 0xFF7F_FFFF]); // s_and_b32 s11, s11, 0xFF7F_FFFF
        words.extend(v_mov_literal(1, byte_off));
    };
    for (idx, comps, src) in [
        (0u32, 3u32, [0x3FC0_0000u32, 0x3E80_0000, 0x4080_0000, 0]),
        (1, 3, [0x4080_0000, 0x3F00_0000, 0x3FA0_0000, 0]),
        (2, 4, [ONE, HALF, 0, ONE]),
        (3, 4, [ONE, HALF, 0x3E80_0000, 0]),
    ] {
        load_desc_and_addr(&mut words, idx, idx * 16);
        for i in 0..comps {
            words.extend(v_mov_literal(10 + i, src[i as usize]));
        }
        words.extend(mubuf_format(4 + comps - 1, 10, 1, 8, true, false));
        words.extend(mubuf_format(comps - 1, 20, 1, 8, true, false));
        for i in 0..comps {
            words.extend(g_store(20 + i, idx * 16 + 4 * i));
        }
    }
    load_desc_and_addr(&mut words, 4, 4 * 16);
    for (i, &val) in [ONE, HALF, 0x3E80_0000, 0].iter().enumerate() {
        words.extend(v_mov_literal(10 + i as u32, val));
    }
    words.extend(mubuf_format(7, 10, 1, 8, true, false));
    load_desc_and_addr(&mut words, 5, 4 * 16);
    words.extend(mubuf_format(3, 20, 1, 8, true, false));
    for i in 0..4 {
        words.extend(g_store(20 + i, 4 * 16 + 4 * i));
    }
    load_desc_and_addr(&mut words, 6, 5 * 16);
    words.extend(v_mov_literal(10, 0x4000_3C00));
    words.extend(v_mov_literal(11, 0xC400_4200));
    words.extend(mubuf_format(0x87, 10, 1, 8, true, false));
    words.extend(v_mov_literal(20, 0x1111_2222));
    words.extend(v_mov_literal(21, 0xCAFE_3333));
    words.extend(mubuf_format(0x82, 20, 1, 8, true, false));
    words.extend(g_store(20, 5 * 16));
    words.extend(g_store(21, 5 * 16 + 4));
    load_desc_and_addr(&mut words, 7, 6 * 16);
    words.extend(v_mov_literal(10, 0x4400_FFFF));
    words.extend(mubuf_format(0x27, 10, 1, 8, true, false));
    words.extend(v_mov_literal(20, 0x0000_1234));
    words.extend(mubuf_format(0x26, 20, 1, 8, true, false));
    words.extend(g_store(20, 6 * 16));
    words.extend(v_mov_literal(1, 6 * 16 + 8));
    words.extend(v_mov_literal(10, 0xABCD_FFFF));
    words.extend(mubuf_format(0x1B, 10, 1, 8, true, false));
    words.extend(v_mov_literal(1, 6 * 16 + 9));
    words.extend(v_mov_literal(20, 0x0000_5678));
    words.extend(mubuf_format(0x21, 20, 1, 8, true, false));
    words.extend(g_store(20, 6 * 16 + 4));
    words.extend(s_load_x4(8, 8 * 16));
    words.extend([0x870B_FF0B, 0xFF7F_FFFF]);
    words.extend(v_mov_literal(1, 9));
    words.extend(v_mov_literal(2, 4));
    words.extend(v_mov_literal(10, 0xCAFE_BABE));
    words.extend(mubuf_format(4, 10, 1, 8, true, true));
    words.extend(mubuf_format(0, 20, 1, 8, true, true));
    words.extend(g_store(20, 7 * 16));
    for (row_idx, desc_idx) in [(8u32, 9u32), (9, 10), (10, 11)] {
        load_desc_and_addr(&mut words, desc_idx, 0);
        words.extend(mubuf_format(3, 20, 1, 8, true, false));
        for i in 0..4 {
            words.extend(g_store(20 + i, row_idx * 16 + 4 * i));
        }
    }
    for (slot_idx, desc_idx) in [(11u32, 10u32), (12, 12)] {
        load_desc_and_addr(&mut words, desc_idx, slot_idx * 16);
        for i in 0..4 {
            words.extend(v_mov_literal(10 + i, 1 + i));
        }
        words.extend(mubuf_format(7, 10, 1, 8, true, false));
    }
    words.push(S_ENDPGM);

    let prog = build(&words, false);
    let mod_mat = emit_compute(&prog, &no_io(), 4, [1, 1, 1]).expect("emit matrix");
    assert_eq!(mod_mat.required_subgroup_size, None);
    dump_module("tbuffer_rt_demo_matrix", &mod_mat.words);

    const DESCS: u64 = 0x0000_0003_0000_0000;
    const SWIZ: u64 = 0x0000_0004_0000_0000;
    let table_bytes = 13 * 16u32;
    let vsharp_at = |addr: u64, stride: u32, records: u32, w3: u32| -> [u32; 4] {
        [
            addr as u32,
            (((addr >> 32) as u32) & 0xFFFF) | (stride << 16),
            records,
            w3,
        ]
    };
    let sel_bgra = 6 | (5 << 3) | (4 << 6) | (7 << 9);
    let sel_01x1 = 0 | (1 << 3) | (4 << 6) | (1 << 9);
    let sel_1111 = 1 | (1 << 3) | (1 << 6) | (1 << 9);
    let descs = [
        vsharp_at(BUF, 0, table_bytes, (36 << 12) | 0xFAC),
        vsharp_at(BUF, 0, table_bytes, (43 << 12) | 0xFAC),
        vsharp_at(BUF, 0, table_bytes, (50 << 12) | 0xFAC),
        vsharp_at(BUF, 0, table_bytes, (44 << 12) | 0xFAC),
        vsharp_at(BUF, 0, table_bytes, (56 << 12) | 0xFAC),
        vsharp_at(BUF, 0, table_bytes, (56 << 12) | sel_bgra),
        vsharp_at(BUF, 0, table_bytes, (71 << 12) | 0xFAC),
        vsharp_at(BUF, 0, table_bytes, (13 << 12) | 0xFAC),
        [
            SWIZ as u32,
            (((SWIZ >> 32) as u32) & 0xFFFF) | (16 << 16) | (1 << 31),
            16,
            (20 << 12) | 0xFAC,
        ],
        vsharp_at(BUF, 0, 0, (56 << 12) | sel_01x1),
        vsharp_at(BUF, 0, table_bytes, sel_1111),
        vsharp_at(BUF, 0, table_bytes, (3 << 30) | (56 << 12) | sel_1111),
        vsharp_at(BUF, 0, table_bytes, (60 << 12) | sel_bgra),
    ];
    let mut mem = BTreeMap::new();
    put_bytes(&mut mem, BUF, &vec![FILL; table_bytes as usize]);
    put_bytes(&mut mem, SWIZ, &[FILL; 256]);
    for (idx, d) in descs.iter().enumerate() {
        let b: Vec<u8> = d.iter().flat_map(|w| w.to_le_bytes()).collect();
        put_bytes(&mut mem, DESCS + idx as u64 * 16, &b);
    }
    let push = vec![
        DESCS as u32,
        (DESCS >> 32) as u32,
        OUT as u32,
        (OUT >> 32) as u32,
    ];
    eval_spirv(&mod_mat.words, &push, &mut mem);
    assert_eq!(mem[&BUF], 0x881A_03E0);
    assert_eq!(mem[&(BUF + 16)], 0x7A0E_0220);
    assert_eq!(mem[&(BUF + 32)], 0xC008_03FF);
    assert_eq!(mem[&(BUF + 48)], 0x0010_0803);
    assert_eq!(mem[&OUT], 0x3FC0_0000);
    assert_eq!(mem[&(OUT + 5 * 16)], 0x4000_3C00);
    assert_eq!(mem[&(OUT + 5 * 16 + 4)], 0xCAFE_4200);
    assert_eq!(mem[&(OUT + 6 * 16)], 0x4400_1234);
    assert_eq!(mem[&(OUT + 6 * 16 + 4)], 0x00AB_5678);
    assert_eq!(mem[&(SWIZ + 164)], 0xCAFE_BABE);
    assert_eq!(mem[&(OUT + 7 * 16)], 0xCAFE_BABE);
    assert_eq!(mem[&(OUT + 8 * 16 + 4)], ONE);
    assert_eq!(mem[&(OUT + 9 * 16)], 0);
    assert_eq!(mem[&(OUT + 10 * 16)], 0);
    assert_eq!(get_bytes(&mem, BUF + 11 * 16, 16), vec![FILL; 16]);
    assert_eq!(get_bytes(&mem, BUF + 12 * 16, 4), vec![3, 2, 1, 4]);
}

#[test]
fn d16_format_truncates_f32_to_f16_toward_zero() {
    // RFC 0012 §6.2 / O-6: d16 load narrowing uses RTZ (f32_to_f16_truncated),
    // not RNE: 0x3F80_1001 -> 0x3C00 (RNE would be 0x3C01) and 0x477F_F000 ->
    // 0x7BFF (RNE would be 0x7C00).
    let mut tb_words = vec![vop1(1, 1, 0x80), vop1(1, 2, 0x80)];
    tb_words.extend(mtbuf(8, 22, 2, 1, 4, true, false)); // tbuffer_load_format_d16_x (32_FLOAT)
    tb_words.extend(global_store(2, 0));
    tb_words.push(S_ENDPGM);
    let tb_mod = module("tbuffer_d16_rtz", &tb_words);

    let mut rt_words = vec![vop1(1, 1, 0x80), vop1(1, 2, 0x80)];
    rt_words.extend(mubuf_format(0x80, 2, 1, 4, true, false)); // buffer_load_format_d16_x
    rt_words.extend(global_store(2, 0));
    rt_words.push(S_ENDPGM);
    let rt_mod = module("rt_d16_rtz", &rt_words);

    let mut rt_desc = vsharp(4, 1);
    rt_desc[3] = (22 << 12) | 0xFAC;
    for (input, want) in [
        (0x3F80_1001u32, 0x3C00u32),
        (0x477F_F000, 0x7BFF),
        (0x3F80_0000, 0x3C00),
        (0x7FC0_0000, 0x7E00),
        (0x3300_0000, 0x0000),
        (0xB300_0000, 0x8000),
    ] {
        for (tag, mod_ref, desc) in [
            ("tbuffer", &tb_mod, vsharp(4, 1)),
            ("runtime", &rt_mod, rt_desc),
        ] {
            let mut mem = BTreeMap::new();
            put_bytes(&mut mem, BUF, &input.to_le_bytes());
            eval_spirv(&mod_ref.words, &run_push(desc, [0; 4]), &mut mem);
            assert_eq!(
                mem[&OUT] & 0xFFFF,
                want,
                "{tag} d16 rtz input {input:#010x}"
            );
        }
    }
}

#[test]
fn runtime_format_graphics_stages_never_read_lane_id_and_refuse_const_add_tid() {
    let root = RootBlock::layout(&[RootShape::Constants(4)], false).expect("root");
    let bindings = [
        (0, SgprBinding::Constant { field: 0, dword: 0 }),
        (1, SgprBinding::Constant { field: 0, dword: 1 }),
        (2, SgprBinding::Constant { field: 0, dword: 2 }),
        (3, SgprBinding::Constant { field: 0, dword: 3 }),
    ];

    // Dynamic descriptor in Vertex & Fragment: emits with required_subgroup_size == None
    // and no SubgroupLocalInvocationId built-in; dynamic ADD_TID == 1 is unbound (0).
    for (stage_name, cfg, target) in [
        ("vertex", StageConfig::Vertex, 12u32),
        ("fragment", StageConfig::Fragment, 0),
    ] {
        let mut dyn_words = vec![vop1(1, 1, 0x80)];
        dyn_words.extend(mubuf_format(0, 2, 1, 0, true, false)); // buffer_load_format_x v2, v1, s[0:3] offen
        dyn_words.extend([0xF800_080F | (target << 4), 0x0202_0202]); // exp target v2.. done
        dyn_words.push(S_ENDPGM);
        let dyn_prog = build(&dyn_words, false);
        let m = emit_stage(
            &dyn_prog,
            &no_io(),
            RootMode::Root(StageRoot {
                block: &root,
                bindings: &bindings,
            }),
            cfg,
        )
        .expect("emit graphics runtime format");
        assert_eq!(m.required_subgroup_size, None, "{stage_name}");
        assert!(
            subgroup_lane_variable(&instructions(&m.words)).is_none(),
            "{stage_name}: must not declare SubgroupLocalInvocationId"
        );
        dump_module(&format!("rt_gfx_{stage_name}"), &m.words);

        if stage_name == "fragment" {
            let mut mem = BTreeMap::new();
            put_bytes(&mut mem, BUF, &0x3F80_0000u32.to_le_bytes());
            let push_ok = vec![
                BUF as u32,
                (BUF >> 32) as u32,
                4,
                (22 << 12) | 0xFAC, // 32_FLOAT, ADD_TID = 0
            ];
            let outs_ok = eval_spirv_stage(&m.words, &push_ok, &mut mem, &[]);
            assert_eq!(outs_ok[&(30, 0)][0], 0x3F80_0000);

            let push_tid = vec![
                BUF as u32,
                (BUF >> 32) as u32,
                4,
                (1 << 23) | (22 << 12) | 0xFAC, // ADD_TID = 1 -> unbound (0)
            ];
            let outs_tid = eval_spirv_stage(&m.words, &push_tid, &mut mem, &[]);
            assert_eq!(outs_tid[&(30, 0)][0], 0);
        }
    }

    // Constant ADD_TID_ENABLE == 1 in Vertex & Fragment refuses as "buffer add_tid in graphics stage".
    let mut const_tid_words = vec![
        vop1(1, 1, 0x80),
        0xBE83_03FF,
        (1 << 23) | (20 << 12) | 0xFAC, // s_mov_b32 s3, ADD_TID_ENABLE
    ];
    const_tid_words.extend(mubuf_format(0, 2, 1, 0, true, false));
    const_tid_words.push(S_ENDPGM);
    let tid_prog = build(&const_tid_words, false);
    for cfg in [StageConfig::Vertex, StageConfig::Fragment] {
        let err = emit_stage(
            &tid_prog,
            &no_io(),
            RootMode::Root(StageRoot {
                block: &root,
                bindings: &bindings,
            }),
            cfg,
        )
        .unwrap_err();
        match err {
            ShaderError::Unsupported { what, .. } => {
                assert_eq!(what, "buffer add_tid in graphics stage");
            }
            other => panic!("expected buffer add_tid in graphics stage, got {other:?}"),
        }
    }
}

#[test]
fn the_vkhost_demo_programs_match_a_model() {
    // Same hand-encoded machine words as `bin/mubuf/vkhost.rs` (`mubuf --tbuffer --vkhost`).
    use crate::spirv::{RootBlock, RootShape, SgprBinding, emit_compute_root};

    const SLOT_STRIDE: usize = 32;
    const TABLE_ADDR: u64 = 0x0000_0002_0000_0000;
    const DESCS_ADDR: u64 = 0x0000_0003_0000_0000;
    const ATOMIC_ADDR: u64 = 0x0000_0004_0000_0000;

    struct VkCase {
        code: u32,
        texel: u32,
        has_alpha: bool,
        class: Class,
        widths: [u32; 4],
        comps: usize,
        source: [u32; 4],
    }

    let c = |code, texel, has_alpha, class, widths, comps, source| VkCase {
        code,
        texel,
        has_alpha,
        class,
        widths,
        comps,
        source,
    };
    let f = f32::to_bits;
    let cases = [
        c(
            1,
            1,
            false,
            Class::Unorm,
            [8, 0, 0, 0],
            1,
            [f(0.5), 0, 0, 0],
        ),
        c(
            2,
            1,
            false,
            Class::Snorm,
            [8, 0, 0, 0],
            1,
            [f(-0.5), 0, 0, 0],
        ),
        c(5, 1, false, Class::Uint, [8, 0, 0, 0], 1, [42, 0, 0, 0]),
        c(
            6,
            1,
            false,
            Class::Sint,
            [8, 0, 0, 0],
            1,
            [(-42i32) as u32, 0, 0, 0],
        ),
        c(
            7,
            2,
            false,
            Class::Unorm,
            [16, 0, 0, 0],
            1,
            [f(3.0 / 131_070.0), 0, 0, 0],
        ),
        c(
            8,
            2,
            false,
            Class::Snorm,
            [16, 0, 0, 0],
            1,
            [f(-0.5), 0, 0, 0],
        ),
        c(11, 2, false, Class::Uint, [16, 0, 0, 0], 1, [5000, 0, 0, 0]),
        c(
            12,
            2,
            false,
            Class::Sint,
            [16, 0, 0, 0],
            1,
            [(-1234i32) as u32, 0, 0, 0],
        ),
        c(
            13,
            2,
            false,
            Class::Float,
            [16, 0, 0, 0],
            1,
            [0x3F80_1001, 0, 0, 0],
        ),
        c(
            14,
            2,
            false,
            Class::Unorm,
            [8, 8, 0, 0],
            2,
            [f(0.25), f(0.75), 0, 0],
        ),
        c(
            15,
            2,
            false,
            Class::Snorm,
            [8, 8, 0, 0],
            2,
            [f(0.5), f(-1.5), 0, 0],
        ),
        c(18, 2, false, Class::Uint, [8, 8, 0, 0], 2, [300, 7, 0, 0]),
        c(
            19,
            2,
            false,
            Class::Sint,
            [8, 8, 0, 0],
            2,
            [(-200i32) as u32, 200, 0, 0],
        ),
        c(
            20,
            4,
            false,
            Class::Uint,
            [32, 0, 0, 0],
            1,
            [0xDEAD_BEEF, 0, 0, 0],
        ),
        c(
            21,
            4,
            false,
            Class::Sint,
            [32, 0, 0, 0],
            1,
            [(-0x1234_5678i32) as u32, 0, 0, 0],
        ),
        c(
            22,
            4,
            false,
            Class::Float,
            [32, 0, 0, 0],
            1,
            [0x4049_0FDB, 0, 0, 0],
        ),
        c(
            23,
            4,
            false,
            Class::Unorm,
            [16, 16, 0, 0],
            2,
            [f(0.25), f(0.75), 0, 0],
        ),
        c(
            24,
            4,
            false,
            Class::Snorm,
            [16, 16, 0, 0],
            2,
            [f(-2.0), 0x7FC0_0000, 0, 0],
        ),
        c(
            27,
            4,
            false,
            Class::Uint,
            [16, 16, 0, 0],
            2,
            [70_000, 1234, 0, 0],
        ),
        c(
            28,
            4,
            false,
            Class::Sint,
            [16, 16, 0, 0],
            2,
            [(-40_000i32) as u32, 40_000, 0, 0],
        ),
        c(
            29,
            4,
            false,
            Class::Float,
            [16, 16, 0, 0],
            2,
            [0x477F_F000, 0x4049_0FDB, 0, 0],
        ),
        c(
            36,
            4,
            false,
            Class::Float,
            [11, 11, 10, 0],
            3,
            [f(1.5), f(0.25), f(4.0), 0],
        ),
        c(
            50,
            4,
            true,
            Class::Unorm,
            [10, 10, 10, 2],
            4,
            [f(1.0), f(0.5), f(0.25), f(1.0)],
        ),
        c(
            54,
            4,
            true,
            Class::Uint,
            [10, 10, 10, 2],
            4,
            [1023, 512, 256, 3],
        ),
        c(
            56,
            4,
            true,
            Class::Unorm,
            [8, 8, 8, 8],
            4,
            [f(1.0), f(0.5), f(0.25), f(0.0)],
        ),
        c(
            57,
            4,
            true,
            Class::Snorm,
            [8, 8, 8, 8],
            4,
            [f(-0.5), f(0.25), f(-1.0), f(1.0)],
        ),
        c(
            60,
            4,
            true,
            Class::Uint,
            [8, 8, 8, 8],
            4,
            [10, 20, 300, 255],
        ),
        c(
            61,
            4,
            true,
            Class::Sint,
            [8, 8, 8, 8],
            4,
            [(-10i32) as u32, 50, (-128i32) as u32, 127],
        ),
        c(
            62,
            8,
            false,
            Class::Uint,
            [32, 32, 0, 0],
            2,
            [0x1234_5678, 0x9ABC_DEF0, 0, 0],
        ),
        c(
            63,
            8,
            false,
            Class::Sint,
            [32, 32, 0, 0],
            2,
            [i32::MIN as u32, i32::MAX as u32, 0, 0],
        ),
        c(
            64,
            8,
            false,
            Class::Float,
            [32, 32, 0, 0],
            2,
            [f(-0.5), f(2.5), 0, 0],
        ),
        c(
            65,
            8,
            true,
            Class::Unorm,
            [16, 16, 16, 16],
            4,
            [f(0.0), f(0.5), f(1.0), f(0.25)],
        ),
        c(
            66,
            8,
            true,
            Class::Snorm,
            [16, 16, 16, 16],
            4,
            [f(-1.0), f(-0.25), f(0.5), f(1.0)],
        ),
        c(
            69,
            8,
            true,
            Class::Uint,
            [16, 16, 16, 16],
            4,
            [1, 2, 65535, 100_000],
        ),
        c(
            70,
            8,
            true,
            Class::Sint,
            [16, 16, 16, 16],
            4,
            [(-32768i32) as u32, (-5i32) as u32, 100, 32767],
        ),
        c(
            71,
            8,
            true,
            Class::Float,
            [16, 16, 16, 16],
            4,
            [f(-2.0), f(0.5), f(1.0), f(4.0)],
        ),
        c(
            75,
            16,
            true,
            Class::Uint,
            [32, 32, 32, 32],
            4,
            [1, 0xFFFF_FFFF, 0x8000_0000, 0x1234_5678],
        ),
        c(
            76,
            16,
            true,
            Class::Sint,
            [32, 32, 32, 32],
            4,
            [(-1i32) as u32, 0, 42, i32::MIN as u32],
        ),
        c(
            77,
            16,
            true,
            Class::Float,
            [32, 32, 32, 32],
            4,
            [f(1.0), f(-3.25), f(0.125), f(42.0)],
        ),
    ];

    let small_ufloat_val = |field: u32, mant_bits: u32| -> f64 {
        let exp = (field >> mant_bits) & 31;
        let frac = field & ((1 << mant_bits) - 1);
        let scale = 1u32 << mant_bits;
        if exp == 0 {
            f64::from(frac) / f64::from(scale) * 2f64.powi(-14)
        } else {
            (1.0 + f64::from(frac) / f64::from(scale)) * 2f64.powi(exp as i32 - 15)
        }
    };
    let small_ufloat_rtz = |src: u32, mant_bits: u32| -> u32 {
        let x = f32::from_bits(src);
        if x.is_nan() {
            return (0x1F << mant_bits) | (1 << (mant_bits - 1));
        }
        if (src >> 31) != 0 || x <= 0.0 {
            return 0;
        }
        if x.is_infinite() {
            return 0x1F << mant_bits;
        }
        let val = f64::from(x);
        let (mut lo, mut hi) = (0u32, (0x1Eu32 << mant_bits) | ((1 << mant_bits) - 1));
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            if small_ufloat_val(mid, mant_bits) <= val {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        lo
    };
    let small_ufloat_f32 = |field: u32, mant_bits: u32| -> u32 {
        let exp = (field >> mant_bits) & 31;
        let frac = field & ((1 << mant_bits) - 1);
        if exp == 31 {
            if frac == 0 { 0x7F80_0000 } else { 0x7FC0_0000 }
        } else {
            (small_ufloat_val(field, mant_bits) as f32).to_bits()
        }
    };
    let ref_store_w = |class: Class, bits: u32, src: u32| -> u32 {
        let fmt = Fmt {
            code: 0,
            class,
            bits,
            comps: 1,
        };
        match (class, bits) {
            (Class::Float, 32) => src,
            (Class::Float, 16) => f16_toward_zero(src),
            (Class::Float, 11) => small_ufloat_rtz(src, 6),
            (Class::Float, 10) => small_ufloat_rtz(src, 5),
            _ => reference_store(fmt, src),
        }
    };
    let ref_load_w = |class: Class, bits: u32, field: u32| -> u32 {
        let fmt = Fmt {
            code: 0,
            class,
            bits,
            comps: 1,
        };
        match (class, bits) {
            (Class::Float, 32) => field,
            (Class::Float, 16) => reference_load(fmt, field),
            (Class::Float, 11) => small_ufloat_f32(field, 6),
            (Class::Float, 10) => small_ufloat_f32(field, 5),
            _ => reference_load(fmt, field),
        }
    };
    let pack_fields = |widths: &[u32], fields: &[u32]| -> Vec<u8> {
        let total_bits: u32 = widths.iter().sum();
        let mut bytes = vec![0u8; (total_bits as usize).div_ceil(8)];
        let mut bit_pos = 0u32;
        for (&w, &field) in widths.iter().zip(fields) {
            let masked = field & mask(w);
            for b in 0..w {
                if (masked >> b) & 1 != 0 {
                    let at = bit_pos + b;
                    bytes[(at / 8) as usize] |= 1 << (at % 8);
                }
            }
            bit_pos += w;
        }
        bytes
    };

    let s_load_x4_offset = |dst: u32, sbase: u32, offset: u32| -> [u32; 2] {
        [0xF408_0000 | (dst << 6) | (sbase / 2), 0xFA00_0000 | offset]
    };
    let mubuf_format_idxen = |op: u32, vdata: u32, vaddr: u32, base: u32| -> [u32; 2] {
        [
            0xE000_0000 | (op << 18) | (1 << 13),
            (u32::from(crate::gfx10::NULL) << 24) | ((base / 4) << 16) | (vdata << 8) | vaddr,
        ]
    };
    let buffer_store_dword_offen = |vdata: u32, vaddr: u32, base: u32| -> [u32; 2] {
        [
            0xE000_0000 | (0x01C << 18) | (1 << 12),
            (u32::from(crate::gfx10::NULL) << 24) | ((base / 4) << 16) | (vdata << 8) | vaddr,
        ]
    };
    let v_mov_literal = |dst: u32, value: u32| -> [u32; 2] { [0x7E00_02FF | dst << 17, value] };

    // 1. `formats_program`: 39 formats, store + OOB store + load + OOB load.
    let mut fmt_words = Vec::new();
    for (i, case) in cases.iter().enumerate() {
        fmt_words.extend(s_load_x4_offset(8, 0, (i * SLOT_STRIDE) as u32));
        fmt_words.push(0x7E02_0280);
        fmt_words.push(0x7E04_0281);
        for c_idx in 0..4u32 {
            fmt_words.extend(v_mov_literal(12 + c_idx, case.source[c_idx as usize]));
            fmt_words.extend(v_mov_literal(16 + c_idx, 0xDEAD_BEEF));
        }
        fmt_words.extend(mubuf_format_idxen(0x007, 12, 1, 8));
        fmt_words.extend(mubuf_format_idxen(0x007, 16, 2, 8));
        fmt_words.extend(mubuf_format_idxen(0x003, 20, 1, 8));
        fmt_words.extend(mubuf_format_idxen(0x003, 24, 2, 8));
        let base_out = (i * 32) as u32;
        for j in 0..4u32 {
            fmt_words.extend(v_mov_literal(0, base_out + 4 * j));
            fmt_words.extend(buffer_store_dword_offen(20 + j, 0, 4));
        }
        for j in 0..4u32 {
            fmt_words.extend(v_mov_literal(0, base_out + 16 + 4 * j));
            fmt_words.extend(buffer_store_dword_offen(24 + j, 0, 4));
        }
    }
    fmt_words.push(S_ENDPGM);

    // 2. `atomic_program`: 64-lane R32Uint buffer_atomic_add + OOB atomic drop.
    let mut atom_words = Vec::new();
    atom_words.extend(s_load_x4_offset(8, 0, (cases.len() * SLOT_STRIDE) as u32));
    atom_words.push(0x7E02_0281);
    atom_words.push(0x7E04_0280);
    atom_words.extend(mubuf_format_idxen(0x032, 1, 2, 8));
    atom_words.push(0x7E06_0281);
    atom_words.push(0x7E08_0281);
    atom_words.extend(mubuf_format_idxen(0x032, 3, 4, 8));
    atom_words.push(S_ENDPGM);

    let root_block =
        RootBlock::layout(&[RootShape::Table(1), RootShape::Descriptor], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::TableLo { field: 0, range: 0 }),
        (1u8, SgprBinding::TableHi { field: 0, range: 0 }),
        (4u8, SgprBinding::Descriptor { field: 1, dword: 0 }),
        (5u8, SgprBinding::Descriptor { field: 1, dword: 1 }),
        (6u8, SgprBinding::Descriptor { field: 1, dword: 2 }),
        (7u8, SgprBinding::Descriptor { field: 1, dword: 3 }),
    ];

    let fmt_mod = emit_compute_root(
        &build(&fmt_words, false),
        &no_io(),
        &root_block,
        &bindings,
        [1, 1, 1],
        0,
    )
    .expect("emit vkhost formats");
    dump_module("tbuffer_vkhost_formats", &fmt_mod.words);

    let atom_mod = emit_compute_root(
        &build(&atom_words, false),
        &no_io(),
        &root_block,
        &bindings,
        [64, 1, 1],
        0,
    )
    .expect("emit vkhost atomic");
    dump_module("tbuffer_vkhost_atomic", &atom_mod.words);

    let table_bytes = cases.len() * SLOT_STRIDE;
    let out_bytes = cases.len() * 32;
    let mut mem = BTreeMap::new();
    put_bytes(&mut mem, TABLE_ADDR, &vec![FILL; table_bytes]);
    put_bytes(
        &mut mem,
        ATOMIC_ADDR,
        &[0u8, 0, 0, 0, FILL, FILL, FILL, FILL],
    );

    // Populate descriptor table with RFC 0012 §10 typed V#s for all 39 formats + slot 39 R32Uint.
    for (i, case) in cases.iter().enumerate() {
        let addr = TABLE_ADDR + (i * SLOT_STRIDE) as u64;
        let dst_sel = if case.has_alpha { 0xFAC } else { 0x3AC };
        let v = [
            addr as u32,
            ((addr >> 32) as u32 & 0xFFFF) | (case.texel << 16),
            1,
            0x0100_0000 | (case.code << 12) | dst_sel,
        ];
        let b: Vec<u8> = v.iter().flat_map(|w| w.to_le_bytes()).collect();
        put_bytes(&mut mem, DESCS_ADDR + (i * SLOT_STRIDE) as u64, &b);
    }
    let atom_v = [
        ATOMIC_ADDR as u32,
        ((ATOMIC_ADDR >> 32) as u32 & 0xFFFF) | (4 << 16),
        1,
        0x0101_43AC,
    ];
    let atom_b: Vec<u8> = atom_v.iter().flat_map(|w| w.to_le_bytes()).collect();
    put_bytes(
        &mut mem,
        DESCS_ADDR + (cases.len() * SLOT_STRIDE) as u64,
        &atom_b,
    );

    // `eval_spirv` fills `RootBlock` struct members sequentially without padding.
    let push = vec![
        DESCS_ADDR as u32,
        (DESCS_ADDR >> 32) as u32,
        OUT as u32,
        (OUT >> 32) as u32,
        out_bytes as u32,
        0,
    ];
    eval_spirv(&fmt_mod.words, &push, &mut mem);
    eval_spirv_wave(&atom_mod.words, &push, 64, &mut mem);

    for (i, case) in cases.iter().enumerate() {
        let mut fields = [0u32; 4];
        for comp in 0..case.comps {
            fields[comp] = ref_store_w(case.class, case.widths[comp], case.source[comp]);
        }
        let packed = pack_fields(&case.widths[..case.comps], &fields[..case.comps]);
        assert_eq!(packed.len(), case.texel as usize);
        let mut want_slot = [FILL; SLOT_STRIDE];
        want_slot[..case.texel as usize].copy_from_slice(&packed);
        assert_eq!(
            get_bytes(&mem, TABLE_ADDR + (i * SLOT_STRIDE) as u64, SLOT_STRIDE),
            want_slot,
            "stored slot {i} code {}",
            case.code
        );

        let one = match case.class {
            Class::Uint | Class::Sint => 1u32,
            _ => 0x3F80_0000u32,
        };
        for comp in 0..4 {
            let want_in = if comp < case.comps {
                ref_load_w(case.class, case.widths[comp], fields[comp])
            } else if comp == 3 && !case.has_alpha {
                one
            } else {
                0
            };
            let got_in = mem[&(OUT + (i * 32 + comp * 4) as u64)];
            assert_eq!(
                got_in, want_in,
                "in-range load slot {i} code {} comp {comp}",
                case.code
            );

            let want_oob = if comp == 3 && !case.has_alpha { one } else { 0 };
            let got_oob = mem[&(OUT + (i * 32 + 16 + comp * 4) as u64)];
            assert_eq!(
                got_oob, want_oob,
                "OOB load slot {i} code {} comp {comp}",
                case.code
            );
        }
    }
    assert_eq!(mem[&ATOMIC_ADDR], 64);
    assert_eq!(mem[&(ATOMIC_ADDR + 4)], 0xA5A5_A5A5);
}

#[test]
fn subword_aligned_typed_buffer_views_preserve_neighbours() {
    use crate::spirv::{emit_compute_root, RootBlock, RootShape, SgprBinding};

    const DESCS_ADDR: u64 = 0x0000_0003_0000_0000;
    const TABLE_ADDR: u64 = 0x0000_0002_0000_0000;
    const SLOT_STRIDE: usize = 32;
    const FILL: u8 = 0xA5;

    let s_load_x4_offset = |dst: u32, sbase: u32, offset: u32| -> [u32; 2] {
        [0xF408_0000 | (dst << 6) | (sbase / 2), 0xFA00_0000 | offset]
    };
    let mubuf_format_idxen = |op: u32, vdata: u32, vaddr: u32, base: u32| -> [u32; 2] {
        [
            0xE000_0000 | (op << 18) | (1 << 13),
            (u32::from(crate::gfx10::NULL) << 24) | ((base / 4) << 16) | (vdata << 8) | vaddr,
        ]
    };
    let buffer_store_dword_offen = |vdata: u32, vaddr: u32, base: u32| -> [u32; 2] {
        [
            0xE000_0000 | (0x01C << 18) | (1 << 12),
            (u32::from(crate::gfx10::NULL) << 24) | ((base / 4) << 16) | (vdata << 8) | vaddr,
        ]
    };
    let v_mov_literal = |dst: u32, value: u32| -> [u32; 2] { [0x7E00_02FF | dst << 17, value] };

    // Cases: (code, texel, addr_offset, source, expected_bytes, expected_in)
    let cases: [(u32, u32, usize, [u32; 4], &[u8], [u32; 4]); 4] = [
        (5, 1, 1, [0x5A, 0, 0, 0], &[0x5A], [0x5A, 0, 0, 1]), // R8Uint at +1
        (11, 2, 2, [0xBEEF, 0, 0, 0], &[0xEF, 0xBE], [0xBEEF, 0, 0, 1]), // R16Uint at +2
        (5, 1, 3, [0xC3, 0, 0, 0], &[0xC3], [0xC3, 0, 0, 1]), // R8Uint at +3
        (
            18,
            2,
            2,
            [0x12, 0x34, 0, 0],
            &[0x12, 0x34],
            [0x12, 0x34, 0, 1],
        ), // R8G8Uint at +2
    ];

    let mut words = Vec::new();
    for (i, &(_, _, _, source, _, _)) in cases.iter().enumerate() {
        words.extend(s_load_x4_offset(8, 0, (i * SLOT_STRIDE) as u32));
        words.push(0x7E02_0280); // v1 = 0 (in-range texel 0)
        words.push(0x7E04_0281); // v2 = 1 (OOB texel 1)
        for c_idx in 0..4u32 {
            words.extend(v_mov_literal(12 + c_idx, source[c_idx as usize]));
            words.extend(v_mov_literal(16 + c_idx, 0xDEAD_BEEF));
        }
        words.extend(mubuf_format_idxen(0x007, 12, 1, 8)); // in-range store
        words.extend(mubuf_format_idxen(0x007, 16, 2, 8)); // OOB store -> dropped
        words.extend(mubuf_format_idxen(0x003, 20, 1, 8)); // in-range load
        words.extend(mubuf_format_idxen(0x003, 24, 2, 8)); // OOB load -> [0, 0, 0, 1]
        let base_out = (i * 32) as u32;
        for j in 0..4u32 {
            words.extend(v_mov_literal(0, base_out + 4 * j));
            words.extend(buffer_store_dword_offen(20 + j, 0, 4));
        }
        for j in 0..4u32 {
            words.extend(v_mov_literal(0, base_out + 16 + 4 * j));
            words.extend(buffer_store_dword_offen(24 + j, 0, 4));
        }
    }
    words.push(S_ENDPGM);

    let root_block =
        RootBlock::layout(&[RootShape::Table(1), RootShape::Descriptor], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::TableLo { field: 0, range: 0 }),
        (1u8, SgprBinding::TableHi { field: 0, range: 0 }),
        (4u8, SgprBinding::Descriptor { field: 1, dword: 0 }),
        (5u8, SgprBinding::Descriptor { field: 1, dword: 1 }),
        (6u8, SgprBinding::Descriptor { field: 1, dword: 2 }),
        (7u8, SgprBinding::Descriptor { field: 1, dword: 3 }),
    ];
    let emitted = emit_compute_root(
        &build(&words, false),
        &no_io(),
        &root_block,
        &bindings,
        [1, 1, 1],
        0,
    )
    .expect("emit subword aligned typed");

    let table_bytes = cases.len() * SLOT_STRIDE;
    let out_bytes = cases.len() * 32;
    let mut mem = BTreeMap::new();
    put_bytes(&mut mem, TABLE_ADDR, &vec![FILL; table_bytes]);
    for (i, &(code, texel, addr_offset, _, _, _)) in cases.iter().enumerate() {
        let addr = TABLE_ADDR + (i * SLOT_STRIDE + addr_offset) as u64;
        let v = [
            addr as u32,
            ((addr >> 32) as u32 & 0xFFFF) | (texel << 16),
            1,
            0x0100_0000 | (code << 12) | 0x3AC,
        ];
        let b: Vec<u8> = v.iter().flat_map(|w| w.to_le_bytes()).collect();
        put_bytes(&mut mem, DESCS_ADDR + (i * SLOT_STRIDE) as u64, &b);
    }
    let push = vec![
        DESCS_ADDR as u32,
        (DESCS_ADDR >> 32) as u32,
        OUT as u32,
        (OUT >> 32) as u32,
        out_bytes as u32,
        0,
    ];
    eval_spirv(&emitted.words, &push, &mut mem);

    for (i, &(_, texel, addr_offset, _, want_bytes, want_in)) in cases.iter().enumerate() {
        let mut want_slot = [FILL; SLOT_STRIDE];
        want_slot[addr_offset..addr_offset + texel as usize].copy_from_slice(want_bytes);
        assert_eq!(
            get_bytes(&mem, TABLE_ADDR + (i * SLOT_STRIDE) as u64, SLOT_STRIDE),
            want_slot,
            "stored subword slot {i}"
        );
        let want_oob = [0, 0, 0, 1];
        for comp in 0..4usize {
            assert_eq!(
                mem[&(OUT + (i * 32 + comp * 4) as u64)],
                want_in[comp],
                "in-range load slot {i} comp {comp}"
            );
            assert_eq!(
                mem[&(OUT + (i * 32 + 16 + comp * 4) as u64)],
                want_oob[comp],
                "OOB load slot {i} comp {comp}"
            );
        }
    }
}

/// One function of `insts` alone, run on `args`. Floats are carried as their
/// bits; supports the structured control flow and opcodes of the format decode.
fn run_function(body: &[(u32, Vec<u32>)], values: &mut [u32], args: &[u32]) -> u32 {
    let mut labels = std::collections::HashMap::new();
    for (idx, (op, o)) in body.iter().enumerate() {
        if *op == 248 {
            labels.insert(o[0], idx);
        }
    }
    let mut params = args.iter();
    let mut ip = 0usize;
    let mut cur_label = 0u32;
    let mut prev_label = 0u32;
    while ip < body.len() {
        let (op, o) = &body[ip];
        let v = |i: usize| values[o[i] as usize];
        let f = |i: usize| f32::from_bits(values[o[i] as usize]);
        let result = match *op {
            54 | 56 | 247 => {
                ip += 1;
                continue;
            }
            248 => {
                cur_label = o[0];
                ip += 1;
                continue;
            }
            245 => {
                let pair = o[2..]
                    .chunks_exact(2)
                    .find(|p| p[1] == prev_label)
                    .expect("phi predecessor");
                values[pair[0] as usize]
            }
            249 => {
                prev_label = cur_label;
                ip = labels[&o[0]];
                continue;
            }
            250 => {
                let target = if v(0) != 0 { o[1] } else { o[2] };
                prev_label = cur_label;
                ip = labels[&target];
                continue;
            }
            251 => {
                let sel = v(0);
                let target = o[2..]
                    .chunks_exact(2)
                    .find(|p| p[0] == sel)
                    .map_or(o[1], |p| p[1]);
                prev_label = cur_label;
                ip = labels[&target];
                continue;
            }
            254 => return v(0),
            55 => *params.next().expect("one argument a parameter"),
            12 => match o[3] {
                38 => v(4).min(v(5)),
                40 if f(4) < f(5) => v(5),
                40 => v(4),
                other => panic!("GLSL instruction {other}"),
            },
            111 => (v(2) as i32 as f32).to_bits(),
            112 => (v(2) as f32).to_bits(),
            124 => v(2),
            128 => v(2).wrapping_add(v(3)),
            130 => v(2).wrapping_sub(v(3)),
            133 => (f(2) * f(3)).to_bits(),
            136 => (f(2) / f(3)).to_bits(),
            169 => {
                if v(2) != 0 {
                    v(3)
                } else {
                    v(4)
                }
            }
            170 => u32::from(v(2) == v(3)),
            171 => u32::from(v(2) != v(3)),
            176 => u32::from(v(2) < v(3)),
            // A shift past the width is undefined: such a value is never used.
            194 => v(2).checked_shr(v(3)).unwrap_or(0),
            195 => (v(2) as i32).checked_shr(v(3)).unwrap_or(0) as u32,
            196 => v(2).checked_shl(v(3)).unwrap_or(0),
            197 => v(2) | v(3),
            199 => v(2) & v(3),
            other => panic!("opcode {other} in the format decode"),
        };
        values[o[1] as usize] = result;
        ip += 1;
    }
    panic!("the function returns a value")
}

/// Section 6.1 for any field width, with the unsigned 11- and 10-bit floats.
fn reference_field(class: u32, bits: u32, field: u32) -> u32 {
    use Class::*;
    let class = [Unorm, Snorm, Uscaled, Sscaled, Uint, Sint, Float][class as usize];
    if class == Float && bits < 16 {
        let (exponent, mantissa) = (field >> (bits - 5), field & mask(bits - 5));
        return match (exponent, mantissa) {
            (31, 0) => 0x7F80_0000,
            (31, _) => 0x7FC0_0000,
            _ => (small_float_value(field, bits) as f32).to_bits(),
        };
    }
    reference_load(
        Fmt {
            code: 0,
            class,
            bits,
            comps: 1,
        },
        field,
    )
}

#[test]
fn the_format_decode_matches_the_reference_for_every_field_value() {
    let module = module("decode_every_field", &runtime_load_program(1, OFFEN));
    let insts = instructions(&module.words);
    // The decode is the one function of eight parameters.
    let mut body = Vec::new();
    let mut current: Vec<(u32, Vec<u32>)> = Vec::new();
    for (op, operands) in &insts {
        if *op == OP_FUNCTION {
            current.clear();
        }
        current.push((*op, operands.to_vec()));
        if *op == OP_FUNCTION_END && current.iter().filter(|(op, _)| *op == 55).count() == 8 {
            body = current.clone();
        }
    }
    assert!(!body.is_empty(), "the decode function");
    let mut values = vec![0u32; module.words[3] as usize];
    for (op, operands) in &insts {
        match *op {
            41 => values[operands[1] as usize] = 1,
            43 => values[operands[1] as usize] = operands[2],
            _ => {}
        }
    }

    let mut shapes = std::collections::BTreeSet::new();
    for code in 0..128u8 {
        if let Some(row) = crate::spirv::typed_buffer::format_row(code) {
            for i in 0..usize::from(row.comps) {
                shapes.insert((
                    row.class.code(),
                    u32::from(row.widths[i]),
                    u32::from(row.shifts[i]),
                    u32::from(row.dwords[i]),
                ));
            }
        }
    }
    let edges = patterns();
    let mut done = std::collections::BTreeSet::new();
    for (class, bits, shift, dword) in shapes {
        // Every value of a field once for each class and width; the edge
        // patterns at its other places in the texel.
        let fields: Vec<u32> = if bits < 32 && done.insert((class, bits)) {
            (0..1u32 << bits).collect()
        } else {
            edges.iter().map(|e| e & mask(bits)).collect()
        };
        for field in fields {
            for noise in [0, u32::MAX] {
                let mut args = [noise, noise, noise, noise, class, bits, shift, dword];
                args[dword as usize] = (noise & !(mask(bits) << shift)) | field << shift;
                let got = run_function(&body, &mut values, &args);
                let want = reference_field(class, bits, field);
                assert_eq!(
                    got, want,
                    "class {class} bits {bits} shift {shift} dword {dword} field {field:#x}"
                );
            }
        }
    }
}

#[test]
fn subword_aligned_4b_and_8b_formats_static_and_runtime_match_reference() {
    // RDNA2 §8.1.7: 8-bit uniform formats (R8G8B8A8_*) align to 1 byte and
    // 16-bit uniform formats (R16G16_*, R16G16B16A16_*) align to 2 bytes, even
    // when texel_bytes >= 4. Exercise both static tbuffer_* and runtime
    // buffer_*_format_* loads and stores across strided streams whose records
    // alternate between aligned and unaligned addresses.
    let cases: &[(u8, u32, u32, u32, &[[u32; 4]])] = &[
        // (code, comps, offset, stride, per-vertex raw field values)
        (
            23, // R16G16_UNORM (4B texel, 2B align)
            2,
            2,
            6,
            &[
                [0x0000, 0xFFFF, 0, 0],
                [0x4000, 0xC000, 0, 0],
                [0x8000, 0x2345, 0, 0],
            ],
        ),
        (
            24, // R16G16_SNORM (4B texel, 2B align)
            2,
            2,
            6,
            &[
                [0x7FFF, 0x8000, 0, 0],
                [0xC000, 0x3FFF, 0, 0],
                [0x0000, 0x8001, 0, 0],
            ],
        ),
        (
            29, // R16G16_FLOAT (4B texel, 2B align)
            2,
            2,
            6,
            &[
                [0x3C00, 0x4000, 0, 0], // 1.0, 2.0
                [0xC200, 0x3800, 0, 0], // -3.0, 0.5
                [0x4500, 0xBC00, 0, 0], // 5.0, -1.0
            ],
        ),
        (
            66, // R16G16B16A16_SNORM (8B texel, 2B align)
            4,
            2,
            10,
            &[
                [0x7FFF, 0x8000, 0x4000, 0xC000],
                [0x1234, 0xEDCC, 0x0000, 0x8001],
                [0x5555, 0xAAAA, 0x7000, 0x9000],
            ],
        ),
        (
            56, // R8G8B8A8_UNORM (4B texel, 1B align)
            4,
            1,
            5,
            &[
                [0x00, 0x40, 0x80, 0xFF],
                [0x11, 0x55, 0xAA, 0xEE],
                [0x23, 0x67, 0xAB, 0xCD],
                [0x34, 0x78, 0x9C, 0xF0],
            ],
        ),
    ];

    let all_fmts = formats();
    let rt_load_prog = |comps: u32, imm: u16| -> Vec<u32> {
        let mut w = vec![vop1(1, 1, 2)]; // v1 = vindex (s2)
        let mut inst = mubuf_format(comps - 1, 2, 1, 4, false, true);
        inst[0] |= u32::from(imm);
        w.extend(inst);
        w.push(vop1(1, 1, 0x80)); // v1 = 0 for global_store
        for i in 0..comps {
            w.extend(global_store(2 + i, 4 * i));
        }
        w.push(S_ENDPGM);
        w
    };
    let rt_store_prog = |comps: u32, imm: u16| -> Vec<u32> {
        let mut w = vec![vop1(1, 1, 2)]; // v1 = vindex (s2)
        for i in 0..comps {
            w.push(vop1(1, 2 + i, 8 + i)); // v[2..] = s[8..]
        }
        let mut inst = mubuf_format(4 + comps - 1, 2, 1, 4, false, true);
        inst[0] |= u32::from(imm);
        w.extend(inst);
        w.push(S_ENDPGM);
        w
    };
    let st_load_prog = |code: u8, comps: u32, imm: u16| -> Vec<u32> {
        let mut w = vec![vop1(1, 1, 2)]; // v1 = vindex (s2)
        let mut inst = mtbuf(comps - 1, u32::from(code), 2, 1, 4, false, true);
        inst[0] |= u32::from(imm);
        w.extend(inst);
        w.push(vop1(1, 1, 0x80)); // v1 = 0 for global_store
        for i in 0..comps {
            w.extend(global_store(2 + i, 4 * i));
        }
        w.push(S_ENDPGM);
        w
    };
    let st_store_prog = |code: u8, comps: u32, imm: u16| -> Vec<u32> {
        let mut w = vec![vop1(1, 1, 2)]; // v1 = vindex (s2)
        for i in 0..comps {
            w.push(vop1(1, 2 + i, 8 + i)); // v[2..] = s[8..]
        }
        let mut inst = mtbuf(4 + comps - 1, u32::from(code), 2, 1, 4, false, true);
        inst[0] |= u32::from(imm);
        w.extend(inst);
        w.push(S_ENDPGM);
        w
    };

    for &(code, comps, offset, stride, rows) in cases {
        let fmt = *all_fmts.iter().find(|f| f.code == code).expect("format");
        let n_rows = rows.len();
        let buf_len = (n_rows as u32 * stride + 4) as usize;
        let mut stream = vec![FILL; buf_len];
        let mut expected_store = vec![FILL; buf_len];
        for (vi, fields) in rows.iter().enumerate() {
            let start = vi * stride as usize + offset as usize;
            let bytes = texel_bytes(fmt, &fields[..comps as usize]);
            stream[start..start + bytes.len()].copy_from_slice(&bytes);
            let roundtrip: Vec<u32> = fields[..comps as usize]
                .iter()
                .map(|&f| reference_store(fmt, reference_load(fmt, f)))
                .collect();
            let store_bytes = texel_bytes(fmt, &roundtrip);
            expected_store[start..start + store_bytes.len()].copy_from_slice(&store_bytes);
        }

        let st_load = module(
            &format!("tbuffer_unaligned_load_{code}"),
            &st_load_prog(code, comps, offset as u16),
        );
        let st_store = module(
            &format!("tbuffer_unaligned_store_{code}"),
            &st_store_prog(code, comps, offset as u16),
        );
        let rt_load = module(
            &format!("rt_unaligned_load_{code}"),
            &rt_load_prog(comps, offset as u16),
        );
        let rt_store = module(
            &format!("rt_unaligned_store_{code}"),
            &rt_store_prog(comps, offset as u16),
        );

        let st_desc = vsharp(stride, n_rows as u32);
        let mut rt_desc = vsharp(stride, n_rows as u32);
        rt_desc[3] = (u32::from(code) << 12) | 0xFAC;

        for (tag, load_mod, store_mod, desc) in [
            ("static", &st_load, &st_store, st_desc),
            ("runtime", &rt_load, &rt_store, rt_desc),
        ] {
            // Load verification for every vertex in the stream.
            for (vi, fields) in rows.iter().enumerate() {
                let mut mem = BTreeMap::new();
                put_bytes(&mut mem, BUF, &stream);
                let mut push = vec![0u32; 12];
                push[0..2].copy_from_slice(&[OUT as u32, (OUT >> 32) as u32]);
                push[2] = vi as u32;
                push[4..8].copy_from_slice(&desc);
                eval_spirv(&load_mod.words, &push, &mut mem);
                let got: Vec<u32> = (0..comps as u64).map(|i| mem[&(OUT + 4 * i)]).collect();
                let want: Vec<u32> = fields[..comps as usize]
                    .iter()
                    .map(|&f| reference_load(fmt, f))
                    .collect();
                assert_eq!(got, want, "{tag} load code {code} vindex {vi}");
            }

            // Store verification: write all vertices into a FILL buffer and check
            // every texel AND every untouched padding/neighbour byte.
            let mut mem = BTreeMap::new();
            put_bytes(&mut mem, BUF, &vec![FILL; buf_len]);
            for (vi, fields) in rows.iter().enumerate() {
                let mut push = vec![0u32; 12];
                push[0..2].copy_from_slice(&[OUT as u32, (OUT >> 32) as u32]);
                push[2] = vi as u32;
                push[4..8].copy_from_slice(&desc);
                for c_idx in 0..comps as usize {
                    push[8 + c_idx] = reference_load(fmt, fields[c_idx]);
                }
                eval_spirv(&store_mod.words, &push, &mut mem);
            }
            assert_eq!(
                get_bytes(&mem, BUF, buf_len),
                expected_store,
                "{tag} store code {code} must match stream and preserve neighbours"
            );
        }
    }
}

#[test]
fn unaligned_wide_store_is_flat_two_cas_without_nested_loops() {
    const OP_STORE_INSN: u32 = 62;
    const OP_LABEL_INSN: u32 = 248;

    fn split_funcs(words: &[u32]) -> (Vec<(u32, &[u32])>, Vec<(u32, Vec<(u32, Vec<u32>)>)>) {
        let insts = instructions(words);
        let mut funcs: Vec<(u32, Vec<(u32, Vec<u32>)>)> = Vec::new();
        let mut cur_id = None;
        let mut cur_body = Vec::new();
        for &(op, ops) in &insts {
            if op == OP_FUNCTION {
                cur_id = Some(ops[1]);
                cur_body.clear();
            }
            if cur_id.is_some() {
                cur_body.push((op, ops.to_vec()));
            }
            if op == OP_FUNCTION_END
                && let Some(id) = cur_id.take()
            {
                funcs.push((id, std::mem::take(&mut cur_body)));
            }
        }
        (insts, funcs)
    }

    fn check_flat_wide_helper(
        label: &str,
        m: &SpirvModule,
        expected_sites: usize,
        expect_sub2: bool,
    ) {
        let (insts, funcs) = split_funcs(&m.words);
        let sub2_ids: Vec<u32> = funcs
            .iter()
            .filter(|(_, body)| {
                let params = body.iter().filter(|(op, _)| *op == 55).count();
                let cas = body
                    .iter()
                    .filter(|(op, _)| *op == OP_ATOMIC_COMPARE_EXCHANGE)
                    .count();
                params == 4 && cas == 3
            })
            .map(|(id, _)| *id)
            .collect();
        if expect_sub2 {
            assert_eq!(
                sub2_ids.len(),
                1,
                "{label}: expected one 16-bit store helper"
            );
        } else {
            assert!(
                sub2_ids.is_empty(),
                "{label}: static 4B/8B unaligned store must not emit subword_store_helper"
            );
        }

        // `unaligned_wide_store_helper` is the 6-param void function.
        let wide_helpers: Vec<(u32, &[(u32, Vec<u32>)])> = funcs
            .iter()
            .filter(|(_, body)| {
                let params = body.iter().filter(|(op, _)| *op == 55).count();
                let has_sel = body.iter().any(|(op, _)| *op == OP_SELECTION_MERGE);
                let has_loop = body.iter().any(|(op, _)| *op == OP_LOOP_MERGE);
                params == 6 && has_sel && has_loop
            })
            .map(|(id, body)| (*id, body.as_slice()))
            .collect();
        assert_eq!(
            wide_helpers.len(),
            1,
            "{label}: expected one unaligned_wide_store_helper"
        );
        let (helper_id, helper_body) = wide_helpers[0];

        let helper_calls = helper_body
            .iter()
            .filter(|(op, _)| *op == OP_FUNCTION_CALL)
            .count();
        assert_eq!(
            helper_calls, 0,
            "{label}: unaligned_wide_store_helper must make zero OpFunctionCalls"
        );

        let loop_merges: Vec<u32> = helper_body
            .iter()
            .filter(|(op, _)| *op == OP_LOOP_MERGE)
            .map(|(_, ops)| ops[0])
            .collect();
        assert_eq!(
            loop_merges.len(),
            2,
            "{label}: unaligned_wide_store_helper must have exactly 2 flat OpLoopMerges"
        );

        let cas_count = helper_body
            .iter()
            .filter(|(op, _)| *op == OP_ATOMIC_COMPARE_EXCHANGE)
            .count();
        assert_eq!(
            cas_count, 2,
            "{label}: unaligned_wide_store_helper must have exactly 2 atomic CAS ops"
        );

        let store_count = helper_body
            .iter()
            .filter(|(op, _)| *op == OP_STORE_INSN)
            .count();
        assert_eq!(
            store_count, 1,
            "{label}: unaligned_wide_store_helper must have 1 aligned OpStore for middle dword"
        );

        // Verify loops are strictly sequential (zero nesting): no OpLoopMerge
        // appears while inside another loop's [header, merge) region.
        let mut active_merge: Option<u32> = None;
        for (op, ops) in helper_body {
            if *op == OP_LABEL_INSN && active_merge == Some(ops[0]) {
                active_merge = None;
            }
            if *op == OP_LOOP_MERGE {
                assert!(
                    active_merge.is_none(),
                    "{label}: detected nested OpLoopMerge inside unaligned_wide_store_helper"
                );
                active_merge = Some(ops[0]);
            }
        }
        assert!(
            active_merge.is_none(),
            "{label}: unclosed loop merge in unaligned_wide_store_helper"
        );

        let main_body = &funcs
            .iter()
            .find(|(_, body)| body.iter().filter(|(op, _)| *op == 55).count() == 0)
            .expect("main")
            .1;
        let main_wide_calls = main_body
            .iter()
            .filter(|(op, ops)| *op == OP_FUNCTION_CALL && ops[2] == helper_id)
            .count();
        assert_eq!(
            main_wide_calls, expected_sites,
            "{label}: main must invoke unaligned_wide_store_helper once per store site"
        );

        if let Some(&sub2_id) = sub2_ids.first() {
            let main_sub2_calls = main_body
                .iter()
                .filter(|(op, ops)| *op == OP_FUNCTION_CALL && ops[2] == sub2_id)
                .count();
            assert_eq!(
                main_sub2_calls, expected_sites,
                "{label}: main must call sub2_fn directly once per runtime store site"
            );
            let total_sub2_calls = insts
                .iter()
                .filter(|(op, ops)| *op == OP_FUNCTION_CALL && ops[2] == sub2_id)
                .count();
            assert_eq!(
                total_sub2_calls, expected_sites,
                "{label}: sub2_fn must only be called directly from main"
            );
        }
        println!("{label}: {} words", m.words.len());
    }

    // Multi-site runtime-format store shader.
    const SITES: usize = 16;
    let mut rt_words = vec![vop1(1, 1, 2)];
    for i in 0..4u32 {
        rt_words.push(vop1(1, 2 + i, 8 + i));
    }
    for i in 0..SITES {
        let mut inst = mubuf_format(7, 2, 1, 4, false, true);
        inst[0] |= (i as u32) * 16;
        rt_words.extend(inst);
    }
    rt_words.push(S_ENDPGM);
    let rt_mod = module("rt_store_wide_compact", &rt_words);
    check_flat_wide_helper("rt_store_16_sites", &rt_mod, SITES, true);

    // Static unaligned 4B (code 23, R16G16_UNORM; code 56, R8G8B8A8_UNORM)
    // and 8B (code 66, R16G16B16A16_SNORM).
    for (code, comps, label) in [
        (23u32, 2u32, "tbuffer_unaligned_4b_16x2"),
        (56, 4, "tbuffer_unaligned_4b_8x4"),
        (66, 4, "tbuffer_unaligned_8b_16x4"),
    ] {
        let mut w = vec![vop1(1, 1, 2)];
        for i in 0..comps {
            w.push(vop1(1, 2 + i, 8 + i));
        }
        w.extend(mtbuf(4 + comps - 1, code, 2, 1, 4, false, true));
        w.push(S_ENDPGM);
        let m = module(label, &w);
        check_flat_wide_helper(label, &m, 1, false);
    }
}

#[test]
fn unaligned_wide_and_subword_stores_preserve_neighbors_at_all_offsets() {
    let all_fmts = formats();
    let cases: &[(u8, u32, &[u16], [u32; 4])] = &[
        // 4B 1B-aligned: all offsets 0..=3
        (56, 4, &[0, 1, 2, 3], [0x11, 0x55, 0xAA, 0xEE]), // R8G8B8A8_UNORM
        // 4B 2B-aligned: offsets 0, 2
        (23, 2, &[0, 2], [0x1234, 0xABCD, 0, 0]), // R16G16_UNORM
        // 8B 2B-aligned: offsets 0, 2
        (66, 4, &[0, 2], [0x7FFF, 0x8000, 0x2468, 0xDB97]), // R16G16B16A16_SNORM
        // 2B 1B-aligned subword: all offsets 0..=3 (including cross-dword offset 3)
        (14, 2, &[0, 1, 2, 3], [0x3C, 0xC3, 0, 0]), // R8G8_UNORM
    ];

    let st_store_prog = |code: u8, comps: u32, imm: u16| -> Vec<u32> {
        let mut w = vec![vop1(1, 1, 2)];
        for i in 0..comps {
            w.push(vop1(1, 2 + i, 8 + i));
        }
        let mut inst = mtbuf(4 + comps - 1, u32::from(code), 2, 1, 4, false, true);
        inst[0] |= u32::from(imm);
        w.extend(inst);
        w.push(S_ENDPGM);
        w
    };
    let rt_store_prog = |comps: u32, imm: u16| -> Vec<u32> {
        let mut w = vec![vop1(1, 1, 2)];
        for i in 0..comps {
            w.push(vop1(1, 2 + i, 8 + i));
        }
        let mut inst = mubuf_format(4 + comps - 1, 2, 1, 4, false, true);
        inst[0] |= u32::from(imm);
        w.extend(inst);
        w.push(S_ENDPGM);
        w
    };

    const BASE_OFF: u16 = 4;
    const BUF_LEN: usize = 24;
    for &(code, comps, offsets, fields) in cases {
        let fmt = *all_fmts.iter().find(|f| f.code == code).expect("format");
        let values: Vec<u32> = fields[..comps as usize]
            .iter()
            .map(|&f| reference_load(fmt, f))
            .collect();
        let roundtrip: Vec<u32> = values.iter().map(|&v| reference_store(fmt, v)).collect();
        let written = texel_bytes(fmt, &roundtrip);

        for &off in offsets {
            let imm = BASE_OFF + off;
            let st_mod = module(
                &format!("wide_st_{code}_{off}"),
                &st_store_prog(code, comps, imm),
            );
            let rt_mod = module(&format!("wide_rt_{code}_{off}"), &rt_store_prog(comps, imm));

            let st_desc = vsharp(0, BUF_LEN as u32);
            let mut rt_desc = vsharp(0, BUF_LEN as u32);
            rt_desc[3] = (u32::from(code) << 12) | 0xFAC;

            let mut expected = vec![FILL; BUF_LEN];
            let start = imm as usize;
            expected[start..start + written.len()].copy_from_slice(&written);

            for (tag, m, desc) in [("static", &st_mod, st_desc), ("runtime", &rt_mod, rt_desc)] {
                let mut mem = BTreeMap::new();
                put_bytes(&mut mem, BUF, &vec![FILL; BUF_LEN]);
                let mut push = vec![0u32; 12];
                push[0..2].copy_from_slice(&[OUT as u32, (OUT >> 32) as u32]);
                push[4..8].copy_from_slice(&desc);
                for (c_idx, &val) in values.iter().enumerate() {
                    push[8 + c_idx] = val;
                }
                eval_spirv(&m.words, &push, &mut mem);
                assert_eq!(
                    get_bytes(&mem, BUF, BUF_LEN),
                    expected,
                    "{tag} store code {code} offset {off} corrupted neighbor bytes"
                );
            }
        }
    }
}

#[test]
fn runtime_typed_base_address_uses_constant_alignment_masks() {
    fn assert_const_align_base(label: &str, m: &SpirvModule) {
        let insts = instructions(&m.words);
        let u64_ty = type_64(&insts);
        let u32_ty = type_32(&insts, 21);
        let c16 = insts
            .iter()
            .find(|(op, ops)| *op == OP_CONSTANT && ops[0] == u32_ty && ops[2] == 16)
            .map(|(_, ops)| ops[1])
            .expect("u32 constant 16");
        let mask2 = u64_constant_id(&insts, u64_ty, 0xFFFF_FFFF_FFFF_FFFE);
        let mask4 = u64_constant_id(&insts, u64_ty, 0xFFFF_FFFF_FFFF_FFFC);

        let shl16_ids: Vec<u32> = insts
            .iter()
            .filter(|(op, ops)| {
                *op == OP_SHIFT_LEFT_LOGICAL && ops.len() == 4 && ops[0] == u64_ty && ops[3] == c16
            })
            .map(|(_, ops)| ops[1])
            .collect();
        let raw_bases: Vec<u32> = insts
            .iter()
            .filter(|(op, ops)| {
                *op == OP_SHIFT_RIGHT_ARITHMETIC
                    && ops.len() == 4
                    && ops[0] == u64_ty
                    && shl16_ids.contains(&ops[2])
                    && ops[3] == c16
            })
            .map(|(_, ops)| ops[1])
            .collect();
        assert_eq!(
            raw_bases.len(),
            1,
            "{label}: expected exactly one 48-bit sign-extended raw_base"
        );
        let raw_base = raw_bases[0];

        let mut base_align2 = None;
        let mut base_align4 = None;
        for (op, ops) in &insts {
            if *op != OP_BITWISE_AND || ops.len() != 4 || ops[0] != u64_ty {
                continue;
            }
            let other = if ops[2] == raw_base {
                ops[3]
            } else if ops[3] == raw_base {
                ops[2]
            } else {
                continue;
            };
            if other == mask2 {
                assert!(base_align2.replace(ops[1]).is_none(), "{label}: dup mask2");
            } else if other == mask4 {
                assert!(base_align4.replace(ops[1]).is_none(), "{label}: dup mask4");
            } else {
                panic!(
                    "{label}: raw_base masked by non-constant or unexpected id {other} (mask2={mask2}, mask4={mask4})"
                );
            }
        }
        let base_align2 = base_align2.expect("raw_base & !1u64");
        let base_align4 = base_align4.expect("raw_base & !3u64");

        let base_2_or_4 = insts
            .iter()
            .find_map(|(op, ops)| {
                (*op == OP_SELECT
                    && ops.len() == 5
                    && ops[0] == u64_ty
                    && ops[3] == base_align2
                    && ops[4] == base_align4)
                    .then(|| ops[1])
            })
            .unwrap_or_else(|| {
                panic!("{label}: missing OpSelect(is_align2, base_align2, base_align4)")
            });
        let has_final_sel = insts.iter().any(|(op, ops)| {
            *op == OP_SELECT
                && ops.len() == 5
                && ops[0] == u64_ty
                && ops[3] == raw_base
                && ops[4] == base_2_or_4
        });
        assert!(
            has_final_sel,
            "{label}: missing OpSelect(is_align1, raw_base, base_2_or_4)"
        );
    }

    let load_prog = |comps: u32| -> Vec<u32> {
        let mut w = vec![vop1(1, 1, 2)]; // v1 = vindex (s2)
        w.extend(mubuf_format(comps - 1, 2, 1, 4, false, true));
        w.push(vop1(1, 1, 0x80)); // v1 = 0 for global_store
        for i in 0..comps {
            w.extend(global_store(2 + i, 4 * i));
        }
        w.push(S_ENDPGM);
        w
    };
    let store_prog = |comps: u32| -> Vec<u32> {
        let mut w = vec![vop1(1, 1, 2)]; // v1 = vindex (s2)
        for i in 0..comps {
            w.push(vop1(1, 2 + i, 8 + i)); // v[2..] = s[8..]
        }
        w.extend(mubuf_format(4 + comps - 1, 2, 1, 4, false, true));
        w.push(S_ENDPGM);
        w
    };

    let rt_load = module("rt_const_align_load", &load_prog(4));
    let rt_store = module("rt_const_align_store", &store_prog(4));
    assert_const_align_base("rt_load_helper", &rt_load);
    assert_const_align_base("runtime_buffer_address", &rt_store);

    // Check unaligned V# base addresses for 1B-, 2B-, and 4B-aligned 4B texels.
    let all_fmts = formats();
    let cases: &[(u8, u32, u64, [u32; 4])] = &[
        (56, 4, 1, [0x11, 0x55, 0xAA, 0xEE]), // R8G8B8A8_UNORM (1B align)
        (56, 4, 2, [0x22, 0x66, 0x99, 0xDD]), // R8G8B8A8_UNORM (1B align)
        (56, 4, 3, [0x33, 0x77, 0x88, 0xCC]), // R8G8B8A8_UNORM (1B align)
        (23, 2, 1, [0x4000, 0xC000, 0, 0]),   // R16G16_UNORM (2B align -> & !1)
        (23, 2, 2, [0x8000, 0x2345, 0, 0]),   // R16G16_UNORM (2B align -> & !1)
        (23, 2, 3, [0x1234, 0xABCD, 0, 0]),   // R16G16_UNORM (2B align -> & !1)
        (20, 1, 1, [0xDEADBEEF, 0, 0, 0]),    // R32_UINT (4B align -> & !3)
        (20, 1, 2, [0xCAFEBABE, 0, 0, 0]),    // R32_UINT (4B align -> & !3)
        (20, 1, 3, [0x01234567, 0, 0, 0]),    // R32_UINT (4B align -> & !3)
    ];

    for &(code, comps, base_skew, fields) in cases {
        let fmt = *all_fmts.iter().find(|f| f.code == code).expect("format");
        let align = u64::from(fmt.bits / 8);
        let raw_base = BUF | base_skew;
        let aligned_base = raw_base & !(align - 1);
        let buf_len = 16usize;
        let raw_bytes = texel_bytes(fmt, &fields[..comps as usize]);
        let mut init = vec![FILL; buf_len];
        let start = (aligned_base - BUF) as usize;
        init[start..start + raw_bytes.len()].copy_from_slice(&raw_bytes);

        let desc = [
            raw_base as u32,
            (raw_base >> 32) as u32 | (4 << 16),
            1,
            (u32::from(code) << 12) | 0xFAC,
        ];

        // Load with unaligned V# base.
        let lm = module(
            &format!("rt_const_align_l_{code}_{base_skew}"),
            &load_prog(comps),
        );
        let mut mem = BTreeMap::new();
        put_bytes(&mut mem, BUF, &init);
        let mut push = vec![0u32; 12];
        push[0..2].copy_from_slice(&[OUT as u32, (OUT >> 32) as u32]);
        push[4..8].copy_from_slice(&desc);
        eval_spirv(&lm.words, &push, &mut mem);
        let got: Vec<u32> = (0..comps as u64).map(|i| mem[&(OUT + 4 * i)]).collect();
        let want: Vec<u32> = fields[..comps as usize]
            .iter()
            .map(|&f| reference_load(fmt, f))
            .collect();
        assert_eq!(got, want, "rt load code {code} skew {base_skew}");

        // Store with unaligned V# base.
        let sm = module(
            &format!("rt_const_align_s_{code}_{base_skew}"),
            &store_prog(comps),
        );
        let mut smem = BTreeMap::new();
        put_bytes(&mut smem, BUF, &vec![FILL; buf_len]);
        let mut spush = vec![0u32; 12];
        spush[0..2].copy_from_slice(&[OUT as u32, (OUT >> 32) as u32]);
        spush[4..8].copy_from_slice(&desc);
        for c_idx in 0..comps as usize {
            spush[8 + c_idx] = want[c_idx];
        }
        eval_spirv(&sm.words, &spush, &mut smem);
        let roundtrip: Vec<u32> = want.iter().map(|&v| reference_store(fmt, v)).collect();
        let store_bytes = texel_bytes(fmt, &roundtrip);
        let mut expected = vec![FILL; buf_len];
        expected[start..start + store_bytes.len()].copy_from_slice(&store_bytes);
        assert_eq!(
            get_bytes(&smem, BUF, buf_len),
            expected,
            "rt store code {code} skew {base_skew}"
        );
    }
}
