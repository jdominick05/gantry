//! Value-based tests for the carry, 64-bit compare and 64-bit scalar family
//! (`spirv/wide.rs`). Every case executes the emitted module with the
//! interpreter in `tests/mod.rs` and compares the stores against a Rust
//! reference written with the ISA's widening arithmetic.
use super::*;

const OUT: u64 = 0x0000_0001_0000_1000;

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | op << 9 | src0
}

const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    op << 25 | vdst << 17 | vsrc1 << 9 | src0
}

const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | op << 17 | vsrc1 << 9 | src0
}

/// A VOP3 word pair; `sdst` lands in bits 14:8 (the VOP3B carry-out).
const fn vop3(op: u32, vdst: u32, sdst: u32, src: [u32; 3]) -> [u32; 2] {
    [
        0xD400_0000 | op << 16 | sdst << 8 | vdst,
        src[2] << 18 | src[1] << 9 | src[0],
    ]
}

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | op << 8 | ssrc0
}

const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | op << 23 | sdst << 16 | ssrc1 << 8 | ssrc0
}

/// `global_store_dword v[addr], v[data], s[0:1] offset:N`.
const fn store(addr: u32, data: u32, offset: u32) -> [u32; 2] {
    [0xDC70_8000 | offset, data << 8 | addr]
}

const S_ENDPGM: u32 = 0xBF81_0000;
const VCC: u32 = 106;
const V: u32 = 256;
/// `v_cndmask_b32 v[d], 0, 1, <mask>` (VOP3 0x101).
const fn mask_to_vgpr(vdst: u32, mask: u32) -> [u32; 2] {
    vop3(0x101, vdst, 0, [0x80, 0x81, mask])
}

fn run(module: &SpirvModule, operands: &[u32], count: u64) -> Vec<u32> {
    let mut push = vec![OUT as u32, (OUT >> 32) as u32];
    push.extend(operands);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(&module.words, &push, &mut mem);
    (0..count)
        .map(|i| {
            *mem.get(&(OUT + 4 * i))
                .unwrap_or_else(|| panic!("no store at +{}", 4 * i))
        })
        .collect()
}

fn emit(name: &str, words: &[u32], push_dwords: u32) -> SpirvModule {
    let program = build(words, false);
    let module = emit_compute(&program, &no_io(), push_dwords, [1, 1, 1])
        .unwrap_or_else(|error| panic!("{name}: {error:?}"));
    dump_module(name, &module.words);
    module
}

/// Operands that reach every carry, borrow and ordering boundary.
const EDGES: [u32; 9] = [
    0,
    1,
    2,
    0x7FFF_FFFF,
    0x8000_0000,
    0x8000_0001,
    0xFFFF_FFFE,
    0xFFFF_FFFF,
    0x1234_5678,
];

/// The ISA's `(D, carry)` for one carry op over `(a, b, cin)`.
fn carry_reference(name: &str, a: u32, b: u32, cin: bool) -> (u32, bool) {
    let (a, b, c) = (u64::from(a), u64::from(b), u64::from(cin));
    let (x, y) = if name.starts_with("v_subrev") {
        (b, a)
    } else {
        (a, b)
    };
    let with_carry = name.contains("_ci_u32");
    let c = if with_carry { c } else { 0 };
    if name.starts_with("v_add") {
        let sum = x + y + c;
        (sum as u32, sum >= 1 << 32)
    } else {
        ((x.wrapping_sub(y).wrapping_sub(c)) as u32, y + c > x)
    }
}

/// `v1 = s2; v2 = s3; v3 = 0; vcc = (s4 != 0); <op>; store D, carry`.
fn carry_program(op: &[u32], carry_mask: u32) -> Vec<u32> {
    let mut words = vec![
        vop1(1, 1, 2),    // v_mov_b32 v1, s2
        vop1(1, 2, 3),    // v_mov_b32 v2, s3
        vop1(1, 3, 0x80), // v_mov_b32 v3, 0
        vop1(1, 0, 0x80), // v_mov_b32 v0, 0 (store address)
        vopc(0xC5, 4, 3), // v_cmp_ne_u32 vcc, s4, v3
    ];
    words.extend_from_slice(op);
    words.extend(mask_to_vgpr(5, carry_mask));
    words.extend(store(0, 4, 0));
    words.extend(store(0, 5, 4));
    words.push(S_ENDPGM);
    words
}

#[test]
fn vector_carry_ops_match_the_isa_for_every_edge_and_carry_in() {
    // (name, encoding, carry-out mask register)
    let cases: [(&str, Vec<u32>, u32); 9] = [
        (
            "v_add_co_u32",
            vop3(0x30F, 4, 10, [V + 1, V + 2, 0]).to_vec(),
            10,
        ),
        (
            "v_sub_co_u32",
            vop3(0x310, 4, 10, [V + 1, V + 2, 0]).to_vec(),
            10,
        ),
        (
            "v_subrev_co_u32",
            vop3(0x319, 4, VCC, [V + 1, V + 2, 0]).to_vec(),
            VCC,
        ),
        // VOP2 `_ci` forms: carry-in and carry-out are VCC.
        ("v_add_co_ci_u32", vec![vop2(0x28, 4, V + 1, 2)], VCC),
        ("v_sub_co_ci_u32", vec![vop2(0x29, 4, V + 1, 2)], VCC),
        ("v_subrev_co_ci_u32", vec![vop2(0x2A, 4, V + 1, 2)], VCC),
        // VOP3 `_ci` forms with an SGPR carry-out and VCC carry-in. The
        // `_vop3` suffix keeps their dump names apart from the VOP2 forms
        // above, which carry the same operation names.
        (
            "v_add_co_ci_u32_vop3",
            vop3(0x128, 4, 12, [V + 1, V + 2, VCC]).to_vec(),
            12,
        ),
        (
            "v_sub_co_ci_u32_vop3",
            vop3(0x129, 4, 12, [V + 1, V + 2, VCC]).to_vec(),
            12,
        ),
        (
            "v_subrev_co_ci_u32_vop3",
            vop3(0x12A, 4, 12, [V + 1, V + 2, VCC]).to_vec(),
            12,
        ),
    ];
    for (name, op, mask) in cases {
        let module = emit(name, &carry_program(&op, mask), 5);
        for a in EDGES {
            for b in EDGES {
                for cin in [false, true] {
                    let got = run(&module, &[a, b, u32::from(cin)], 2);
                    let (d, carry) = carry_reference(name, a, b, cin);
                    assert_eq!(
                        (got[0], got[1]),
                        (d, u32::from(carry)),
                        "{name} a={a:#x} b={b:#x} cin={cin}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_64_bit_add_chain_carries_across_dwords() {
    // s[2:3] + s[4:5] as one 64-bit add: v_add_co_u32 then v_add_co_ci_u32.
    let mut words = vec![
        vop1(1, 1, 2), // v1 = s2
        vop1(1, 2, 3), // v2 = s3
        vop1(1, 0, 0x80),
    ];
    words.extend(vop3(0x30F, 6, VCC, [V + 1, 4, 0])); // v6, vcc = v1 + s4
    words.push(vop2(0x28, 7, 5, 2)); // v7, vcc = s5 + v2 + vcc
    words.extend(mask_to_vgpr(8, VCC));
    words.extend(store(0, 6, 0));
    words.extend(store(0, 7, 4));
    words.extend(store(0, 8, 8));
    words.push(S_ENDPGM);
    let module = emit("carry_chain_add64", &words, 6);
    let values = [
        0u64,
        1,
        0xFFFF_FFFF,
        0x1_0000_0000,
        0x7FFF_FFFF_FFFF_FFFF,
        0xFFFF_FFFF_FFFF_FFFF,
        0x1234_5678_9ABC_DEF0,
    ];
    for a in values {
        for b in values {
            let got = run(
                &module,
                &[a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32],
                3,
            );
            let (sum, overflow) = a.overflowing_add(b);
            assert_eq!(
                (got[0], got[1], got[2]),
                (sum as u32, (sum >> 32) as u32, u32::from(overflow)),
                "{a:#x} + {b:#x}"
            );
        }
    }
}

#[test]
fn carry_ops_read_f32_typed_vgprs_as_raw_bits() {
    // v_cvt_f32_u32 makes v1 an f32 value; the carry op reads its bits.
    let mut words = vec![
        vop1(6, 1, 2), // v_cvt_f32_u32 v1, s2
        vop1(1, 2, 3), // v_mov_b32 v2, s3
        vop1(1, 0, 0x80),
    ];
    words.extend(vop3(0x30F, 4, 10, [V + 1, V + 2, 0]));
    words.extend(mask_to_vgpr(5, 10));
    words.extend(store(0, 4, 0));
    words.extend(store(0, 5, 4));
    words.push(S_ENDPGM);
    let module = emit("carry_f32_operand", &words, 4);
    for (a, b) in [(3u32, 0xFFFF_FFFFu32), (1, 0xC07F_FFFF), (7, 5)] {
        let bits = (a as f32).to_bits();
        let got = run(&module, &[a, b], 2);
        let (sum, carry) = bits.overflowing_add(b);
        assert_eq!((got[0], got[1]), (sum, u32::from(carry)), "{a} {b:#x}");
    }
}

fn cmp64_reference(pred: usize, signed: bool, a: u64, b: u64) -> bool {
    let ordering = if signed {
        (a as i64).cmp(&(b as i64))
    } else {
        a.cmp(&b)
    };
    use std::cmp::Ordering::*;
    match pred {
        0 => false,
        1 => ordering == Less,
        2 => ordering == Equal,
        3 => ordering != Greater,
        4 => ordering == Greater,
        5 => ordering != Equal,
        6 => ordering != Less,
        _ => true,
    }
}

const PAIRS: [u64; 10] = [
    0,
    1,
    0xFFFF_FFFF,
    0x1_0000_0000,
    0x1_0000_0001,
    0x7FFF_FFFF_FFFF_FFFF,
    0x8000_0000_0000_0000,
    0x8000_0000_FFFF_FFFF,
    0xFFFF_FFFF_0000_0000,
    0xFFFF_FFFF_FFFF_FFFF,
];

#[test]
fn compares_64_order_hi_lo_pairs_for_every_predicate() {
    const PREDICATES: [&str; 8] = ["f", "lt", "eq", "le", "gt", "ne", "ge", "t"];
    for signed in [false, true] {
        for (pred, label) in PREDICATES.iter().enumerate() {
            let op = if signed { 0xA0 } else { 0xE0 } + pred as u32;
            let ty = if signed { "i64" } else { "u64" };
            // VOPC: v_cmp vcc, v[1:2], v[3:4]; and VOP3 into s[10:11] with
            // an SGPR pair as the first source.
            let mut words = vec![
                vop1(1, 1, 2),
                vop1(1, 2, 3),
                vop1(1, 3, 4),
                vop1(1, 4, 5),
                vop1(1, 0, 0x80),
                vopc(op, V + 1, 3),
            ];
            words.extend(mask_to_vgpr(6, VCC));
            words.extend(vop3(op, 10, 0, [2, V + 3, 0]));
            words.extend(mask_to_vgpr(7, 10));
            words.extend(store(0, 6, 0));
            words.extend(store(0, 7, 4));
            words.push(S_ENDPGM);
            let name = format!("v_cmp_{label}_{ty}");
            let module = emit(&name, &words, 6);
            for a in PAIRS {
                for b in PAIRS {
                    let got = run(
                        &module,
                        &[a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32],
                        2,
                    );
                    let want = u32::from(cmp64_reference(pred, signed, a, b));
                    assert_eq!(got, [want, want], "{name} {a:#x} {b:#x}");
                }
            }
        }
    }
}

#[test]
fn compare_64_sign_extends_inline_integer_constants() {
    // v_cmp_eq_i64 vcc, -1, v[1:2] and v_cmp_gt_u64 vcc, 5, v[1:2].
    let mut words = vec![vop1(1, 1, 2), vop1(1, 2, 3), vop1(1, 0, 0x80)];
    words.push(vopc(0xA2, 0xC1, 1));
    words.extend(mask_to_vgpr(6, VCC));
    words.push(vopc(0xE4, 0x85, 1));
    words.extend(mask_to_vgpr(7, VCC));
    words.extend(store(0, 6, 0));
    words.extend(store(0, 7, 4));
    words.push(S_ENDPGM);
    let module = emit("cmp64_inline", &words, 4);
    for value in [u64::MAX, 0xFFFF_FFFF, 4, 5, 0x1_0000_0004] {
        let got = run(&module, &[value as u32, (value >> 32) as u32], 2);
        assert_eq!(
            got,
            [u32::from(value == u64::MAX), u32::from(5 > value)],
            "{value:#x}"
        );
    }
}

#[test]
fn carry_and_compare_64_zero_inactive_lanes_and_cmpx_narrows_exec() {
    // wave64, 4 lanes; v0 = 4 * lane.
    //   v4 = 0x1234 (kept by the masked-off lane)
    //   vcc = (v0 != 8); s_and_saveexec_b64 s[12:13], vcc   (lane 2 off)
    //   v_add_co_u32 v4, s[10:11], -1, 1                    (carry 1)
    //   s_mov_b64 exec, s[12:13]
    //   v5 = s[10:11] ? 1 : 0; store v4 at +0, v5 at +0x100
    //   v_cmpx_lt_u64 v[6:7], v[8:9] with (v0, 0) < (8, 0)    (lanes 0, 1)
    //   store v8 (8) at +0x200
    let mut words = vec![
        0x3400_0082, // v_lshlrev_b32 v0, 2, v0
        vop1(1, 4, 0xFF),
        0x1234,
        vop1(1, 6, V),       // v6 = v0
        vop1(1, 7, 0x80),    // v7 = 0
        vop1(1, 8, 0x88),    // v8 = 8
        vop1(1, 9, 0x80),    // v9 = 0
        vopc(0xC5, 0x88, 0), // v_cmp_ne_u32 vcc, 8, v0
        0xBE8C_246A,         // s_and_saveexec_b64 s[12:13], vcc
    ];
    words.extend(vop3(0x30F, 4, 10, [0xC1, 0x81, 0]));
    words.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    words.extend(mask_to_vgpr(5, 10));
    words.extend(store(0, 4, 0));
    words.extend(store(0, 5, 0x100));
    words.push(vopc(0xF1, V + 6, 8)); // v_cmpx_lt_u64 v[6:7], v[8:9]
    words.extend(store(0, 8, 0x200));
    words.push(S_ENDPGM);
    let program = build(&words, true);
    let module = emit_compute(&program, &thread_id_io(&program), 2, [64, 1, 1]).expect("emit");
    dump_module("carry_cmp64_exec", &module.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(&module.words, &[0x1000, 0], 4, &mut mem);
    let at = |address: u64| mem.get(&address).copied();
    assert_eq!(
        (0..4).map(|lane| at(0x1000 + 4 * lane)).collect::<Vec<_>>(),
        [Some(0), Some(0), Some(0x1234), Some(0)]
    );
    assert_eq!(
        (0..4).map(|lane| at(0x1100 + 4 * lane)).collect::<Vec<_>>(),
        [Some(1), Some(1), Some(0), Some(1)]
    );
    assert_eq!(
        (0..4).map(|lane| at(0x1200 + 4 * lane)).collect::<Vec<_>>(),
        [Some(8), Some(8), None, None]
    );
}

/// `<op> s[6:7], s[2:3], s4; s_cselect_b32 s8, 1, 0; store s6, s7, s8`.
fn scalar_pair_program(op: u32) -> Vec<u32> {
    let mut words = vec![
        op,
        sop2(0x0A, 8, 0x81, 0x80),
        vop1(1, 0, 0x80),
        vop1(1, 1, 6),
        vop1(1, 2, 7),
        vop1(1, 3, 8),
    ];
    words.extend(store(0, 1, 0));
    words.extend(store(0, 2, 4));
    words.extend(store(0, 3, 8));
    words.push(S_ENDPGM);
    words
}

#[test]
fn scalar_64_bit_shifts_mask_the_amount_and_set_scc() {
    let values = [
        0u64,
        1,
        0x8000_0000,
        0x8000_0000_0000_0000,
        0xFFFF_FFFF_FFFF_FFFF,
        0x1234_5678_9ABC_DEF0,
    ];
    let amounts = [0u32, 1, 31, 32, 33, 63, 64, 65, 0xFFFF_FFFF];
    for (name, op) in [
        ("s_lshl_b64", 0x1F),
        ("s_lshr_b64", 0x21),
        ("s_ashr_i64", 0x23),
    ] {
        let module = emit(name, &scalar_pair_program(sop2(op, 6, 2, 4)), 5);
        for value in values {
            for amount in amounts {
                let shift = amount & 63;
                let want = match name {
                    "s_lshl_b64" => value << shift,
                    "s_lshr_b64" => value >> shift,
                    _ => ((value as i64) >> shift) as u64,
                };
                let got = run(&module, &[value as u32, (value >> 32) as u32, amount], 3);
                assert_eq!(
                    got,
                    [want as u32, (want >> 32) as u32, u32::from(want != 0)],
                    "{name} {value:#x} {amount}"
                );
            }
        }
    }
}

#[test]
fn scalar_bfm_b64_builds_the_field_for_every_width_and_offset() {
    // s_bfm_b64 s[6:7], s2, s4 (no SCC: s8 keeps the s_cmp result).
    let mut words = vec![0xBF07_8005]; // s_cmp_lg_u32 s5, 0
    words.extend(scalar_pair_program(sop2(0x25, 6, 2, 4)));
    let module = emit("s_bfm_b64", &words, 6);
    for width in [0u32, 1, 31, 32, 33, 63, 64, 65] {
        for offset in [0u32, 1, 31, 32, 63, 64] {
            let (w, o) = (width & 63, offset & 63);
            let want = ((1u64 << w) - 1) << o;
            let got = run(&module, &[width, 0, offset, 1], 3);
            assert_eq!(
                got,
                [want as u32, (want >> 32) as u32, 1],
                "width {width} offset {offset}"
            );
        }
    }
}

#[test]
fn scalar_64_bit_bit_scans_of_plain_pairs() {
    // s_bcnt1_i32_b64 s6, s[2:3]; s_cselect_b32 s7, 1, 0;
    // s_ff1_i32_b64 s8; s_flbit_i32_b64 s9; s_flbit_i32_i64 s10.
    let mut words = vec![
        sop1(0x10, 6, 2),
        sop2(0x0A, 7, 0x81, 0x80),
        sop1(0x14, 8, 2),
        sop1(0x16, 9, 2),
        sop1(0x18, 10, 2),
        vop1(1, 0, 0x80),
    ];
    for (i, sgpr) in (6..=10).enumerate() {
        words.push(vop1(1, 1, sgpr));
        words.extend(store(0, 1, 4 * i as u32));
    }
    words.push(S_ENDPGM);
    let module = emit("s_bitscan_b64", &words, 4);
    let values = [
        0u64,
        1,
        0x8000_0000,
        0x1_0000_0000,
        0x8000_0000_0000_0000,
        0xFFFF_FFFF_FFFF_FFFF,
        0xFFFF_FFFF_FFFF_FFFE,
        0x4000_0000_0000_0000,
        0x0000_0000_0001_0000,
        0xF000_0000_0000_0001,
    ];
    for value in values {
        let got = run(&module, &[value as u32, (value >> 32) as u32], 5);
        let count = value.count_ones();
        let ff1 = if value == 0 {
            u32::MAX
        } else {
            value.trailing_zeros()
        };
        let flbit = if value == 0 {
            u32::MAX
        } else {
            value.leading_zeros()
        };
        let signed = value ^ (((value as i64) >> 63) as u64);
        let flbit_i = if signed == 0 {
            u32::MAX
        } else {
            signed.leading_zeros()
        };
        assert_eq!(
            got,
            [count, u32::from(count != 0), ff1, flbit, flbit_i],
            "{value:#x}"
        );
    }
}

#[test]
fn scalar_64_bit_bit_scans_of_wave_masks_ballot_the_lanes() {
    // wave64, 64 lanes, v0 = lane:
    //   v_cmp_gt_u32 vcc, s2, v0       (lanes below s2)
    //   s_bcnt1_i32_b64 s6, vcc ; s_ff1_i32_b64 s7, vcc ; s_flbit_i32_b64 s8, vcc
    //   s_bcnt1_i32_b64 s9, exec
    //   v_cmp_lt_u32 vcc, s2, v0 ; s_and_saveexec_b64 s[12:13], vcc
    //   s_ff1_i32_b64 s10, s[12:13]   (the saved, full mask)
    //   s_mov_b64 exec, s[12:13]
    //   s_ff1_i32_b64 s11, vcc        (lanes above s2)
    let mut words = vec![
        vopc(0xC4, 2, 0),
        sop1(0x10, 6, VCC),
        sop1(0x14, 7, VCC),
        sop1(0x16, 8, VCC),
        sop1(0x10, 9, 126),
        vopc(0xC1, 2, 0),
        0xBE8C_246A,
        sop1(0x14, 10, 12),
        0xBEFE_040C,
        sop1(0x14, 11, VCC),
        vop1(1, 1, 0x80),
    ];
    for (i, sgpr) in (6..=11).enumerate() {
        words.push(vop1(1, 2, sgpr));
        words.extend(store(1, 2, 4 * i as u32));
    }
    words.push(S_ENDPGM);
    let program = build(&words, true);
    let module = emit_compute(&program, &thread_id_io(&program), 3, [64, 1, 1]).expect("emit");
    dump_module("s_bitscan_b64_masks", &module.words);
    assert_eq!(module.required_subgroup_size, Some(64));
    for n in [0u32, 1, 31, 32, 40, 63, 64] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&module.words, &[0x1000, 0, n], 64, &mut mem);
        let got: Vec<u32> = (0..6).map(|i| mem[&(0x1000 + 4 * i)]).collect();
        let below = if n >= 64 { u64::MAX } else { (1u64 << n) - 1 };
        let above = if n >= 63 { 0 } else { u64::MAX << (n + 1) };
        let scan = |mask: u64, f: fn(u64) -> u32| if mask == 0 { u32::MAX } else { f(mask) };
        assert_eq!(
            got,
            [
                below.count_ones(),
                scan(below, u64::trailing_zeros),
                scan(below, u64::leading_zeros),
                64,
                0,
                scan(above, u64::trailing_zeros),
            ],
            "n = {n}"
        );
    }
}

#[test]
fn a_scan_of_an_ordinary_pair_stays_lane_local() {
    let words = [
        sop1(0x10, 6, 2),
        vop1(1, 0, 0x80),
        vop1(1, 1, 6),
        store(0, 1, 0)[0],
        store(0, 1, 0)[1],
        S_ENDPGM,
    ];
    let module = emit("s_bcnt1_pair_lane_local", &words, 4);
    assert_eq!(module.required_subgroup_size, None);
    assert!(!module.uses_subgroup_ballot);
    assert_eq!(run(&module, &[0xF0F0, 0x8000_0001], 1), [10]);
}

#[test]
fn unsupported_wide_forms_are_refused_by_name() {
    let refusal = |words: &[u32], push: u32| compute_refusal(&build(words, false), push);
    // A VOP3B carry op with a negate bit.
    let mut neg = vop3(0x30F, 4, 10, [2, 3, 0]);
    neg[1] |= 1 << 29;
    assert_eq!(refusal(&[neg[0], neg[1], S_ENDPGM], 4), "valu modifier");
    // A carry-out into EXEC.
    let exec = vop3(0x30F, 4, 126, [2, 3, 0]);
    assert_eq!(
        refusal(&[exec[0], exec[1], S_ENDPGM], 4),
        "carry destination"
    );
    // A carry-in from VCC_HI (or a VGPR).
    let cin = vop3(0x128, 4, VCC, [2, 3, VCC + 1]);
    assert_eq!(refusal(&[cin[0], cin[1], S_ENDPGM], 5), "carry mask");
    // v_lshlrev_b64 with modifier, 64-bit literal, and raw mask read.
    let mut lshl_mod = vop3(0x2FF, 4, 0, [0x81, V + 2, 0]);
    lshl_mod[0] |= 1 << 15; // clamp=1
    assert_eq!(
        refusal(&[lshl_mod[0], lshl_mod[1], S_ENDPGM], 4),
        "valu modifier"
    );
    let lshl_lit = vop3(0x2FF, 4, 0, [0x81, 0xFF, 0]);
    assert_eq!(
        refusal(&[lshl_lit[0], lshl_lit[1], 7, S_ENDPGM], 4),
        "64-bit literal"
    );
    let lshl_vcc = vop3(0x2FF, 4, 0, [0x81, VCC, 0]);
    emit_compute(
        &build(
            &[
                sop1(0x04, VCC, 0),
                lshl_vcc[0],
                lshl_vcc[1],
                S_ENDPGM,
            ],
            false,
        ),
        &no_io(),
        4,
        [1, 1, 1],
    )
    .expect("v_lshlrev_b64 reading scalar vcc pair (#486)");
    assert_eq!(
        refusal(&[0xBEEA_047E, lshl_vcc[0], lshl_vcc[1], S_ENDPGM], 4),
        "raw mask read"
    );
    let lshl_mask = vop3(0x2FF, 4, 0, [0x81, 12, 0]);
    assert_eq!(
        refusal(&[0xBE8C_047E, lshl_mask[0], lshl_mask[1], S_ENDPGM], 4),
        "raw mask read"
    );
    // Clamp on 64-bit compare stays refused as valu modifier.
    let mut cmp_clamp = vop3(0xE1, 10, 0, [V + 2, V + 4, 0]);
    cmp_clamp[0] |= 1 << 15;
    assert_eq!(
        refusal(&[cmp_clamp[0], cmp_clamp[1], S_ENDPGM], 4),
        "valu modifier"
    );
    // A 32-bit literal or a float constant as a 64-bit operand.
    assert_eq!(
        refusal(&[vop1(1, 1, 2), vopc(0xE1, 0xFF, 1), 7, S_ENDPGM], 4),
        "64-bit literal"
    );
    assert_eq!(
        refusal(&[vop1(1, 1, 2), vopc(0xE1, 0xF2, 1), S_ENDPGM], 4),
        "64-bit literal"
    );
    assert_eq!(
        refusal(&[sop2(0x1F, 6, 0xFF, 2), 7, S_ENDPGM], 4),
        "64-bit literal"
    );
    // A 64-bit shift into EXEC lowers as a per-lane integer mask (#491);
    // into VCC it lowers as a scalar pair (#486).
    for wave64 in [false, true] {
        let lanes = if wave64 { 64 } else { 32 };
        let mut shl_exec = vec![
            sop1(0x04, 6, 126),          // s_mov_b64 s[6:7], exec
            vop1(1, 1, 128),             // v1 = 0
            sop2(0x1F, 126, 2, 4),       // s_lshl_b64 exec, s[2:3], s4
            vop1(1, 1, 129),             // v1 = 1
            sop1(0x04, 126, 6),          // restore exec
            0x3400_0082,                 // v_lshlrev_b32 v0, 2, v0
        ];
        shl_exec.extend(store(0, 1, 0));
        shl_exec.push(S_ENDPGM);
        let prog = build(&shl_exec, wave64);
        let m = emit_compute(&prog, &thread_id_io(&prog), 5, [lanes, 1, 1])
            .expect("s_lshl_b64 exec (#491)");
        dump_module(&format!("wide_s_lshl_b64_exec_w64_{wave64}"), &m.words);
        let val = 0x1000_0005_u64;
        let shift = 3u32;
        let want_mask = val << shift;
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &m.words,
            &[OUT as u32, (OUT >> 32) as u32, val as u32, (val >> 32) as u32, shift],
            lanes as usize,
            &mut mem,
        );
        for l in 0..lanes {
            assert_eq!(
                mem.get(&(OUT + 4 * u64::from(l))).copied(),
                Some(u32::from((want_mask >> l) & 1 != 0)),
                "s_lshl_b64 exec w64={wave64} lane {l}"
            );
        }
    }
    emit_compute(
        &build(&[sop2(0x1F, VCC, 2, 4), S_ENDPGM], false),
        &no_io(),
        5,
        [1, 1, 1],
    )
    .expect("s_lshl_b64 vcc (#486)");
}

/// The carry / 64-bit section's console programs and their expected
/// readbacks. `crates/gfx10-spv/src/spirv/tests/wide.rs` runs the same words
/// (`demo_words_match_the_scc_wide_section`); change both.
mod wide_programs {
    const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
        0x7E00_0000 | vdst << 17 | op << 9 | src0
    }
    const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
        op << 25 | vdst << 17 | vsrc1 << 9 | src0
    }
    const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
        0x7C00_0000 | op << 17 | vsrc1 << 9 | src0
    }
    const fn vop3(op: u32, vdst: u32, sdst: u32, src: [u32; 3]) -> [u32; 2] {
        [
            0xD400_0000 | op << 16 | sdst << 8 | vdst,
            src[2] << 18 | src[1] << 9 | src[0],
        ]
    }
    const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | op << 8 | ssrc0
    }
    const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
        0x8000_0000 | op << 23 | sdst << 16 | ssrc1 << 8 | ssrc0
    }
    const VCC: u32 = 106;
    const V: u32 = 256;

    /// The lane-local section's 64-bit operands: `A` is negative as `i64`
    /// and above `B` as `u64`, and both low dwords carry out of bit 31.
    pub const A: u64 = 0xFFFF_FFFF_8000_0001;
    pub const B: u64 = 0x0000_0001_8000_0001;

    struct Asm {
        words: Vec<u32>,
        slot: u32,
    }

    impl Asm {
        /// `global_store_dword v1, v[vgpr], s[0:1] offset:4*slot` (v1 = 0).
        fn store_v(&mut self, vgpr: u32) {
            self.words
                .extend([0xDC70_8000 | (4 * self.slot), vgpr << 8 | 1]);
            self.slot += 1;
        }
        fn store_s(&mut self, sgpr: u32) {
            self.words.push(vop1(1, 0, sgpr));
            self.store_v(0);
        }
        /// `v[vdst] = mask ? 1 : 0` (`v_cndmask_b32`, VOP3).
        fn mask(&mut self, vdst: u32, mask: u32) {
            self.words.extend(vop3(0x101, vdst, 0, [0x80, 0x81, mask]));
        }
    }

    /// One invocation: the 64-bit scalar shifts, `s_bfm_b64` and bit scans,
    /// the three 64-bit carry/borrow chains and the twelve ordered 64-bit
    /// compares, every result stored in order.
    pub fn lane_words() -> Vec<u32> {
        let mut a = Asm {
            words: Vec::new(),
            slot: 0,
        };
        for (sgpr, value) in [
            (2, A as u32),
            (3, (A >> 32) as u32),
            (4, B as u32),
            (5, (B >> 32) as u32),
        ] {
            a.words.extend([sop1(0x03, sgpr, 0xFF), value]);
        }
        a.words.push(sop1(0x03, 24, 0x80)); // s24 = 0
        a.words.push(sop1(0x03, 25, 0x80)); // s25 = 0
        a.words.push(vop1(1, 1, 0x80)); // v1 = 0 (the store address)
        // s_lshl_b64 / s_lshr_b64 / s_ashr_i64 s[6:7], s[2:3], 36; SCC.
        for op in [0x1F, 0x21, 0x23] {
            a.words.push(sop2(op, 6, 2, 0xA4));
            a.words.push(sop2(0x0A, 8, 0x81, 0x80)); // s_cselect_b32 s8, 1, 0
            a.store_s(6);
            a.store_s(7);
            a.store_s(8);
        }
        // s_bfm_b64 s[6:7], 40, 12.
        a.words.push(sop2(0x25, 6, 0xA8, 0x8C));
        a.store_s(6);
        a.store_s(7);
        // Bit scans of A, then of the zero pair s[24:25].
        for (source, signed) in [(2, true), (24, false)] {
            a.words.push(sop1(0x10, 6, source)); // s_bcnt1_i32_b64
            a.words.push(sop2(0x0A, 8, 0x81, 0x80));
            a.words.push(sop1(0x14, 9, source)); // s_ff1_i32_b64
            a.words.push(sop1(0x16, 10, source)); // s_flbit_i32_b64
            for sgpr in [6, 8, 9, 10] {
                a.store_s(sgpr);
            }
            if signed {
                a.words.push(sop1(0x18, 11, source)); // s_flbit_i32_i64
                a.store_s(11);
            }
        }
        a.words.push(vop1(1, 2, 2)); // v2 = s2
        a.words.push(vop1(1, 3, 3)); // v3 = s3
        // A + B: v_add_co_u32 v4, vcc, v2, s4 ; v_add_co_ci_u32 v5, vcc, s5, v3.
        a.words.extend(vop3(0x30F, 4, VCC, [V + 2, 4, 0]));
        a.words.push(vop2(0x28, 5, 5, 3));
        a.mask(6, VCC);
        for vgpr in [4, 5, 6] {
            a.store_v(vgpr);
        }
        // A - B: v_sub_co_u32 v4, s10, v2, s4 ; v_sub_co_ci_u32 v5, s12, v3, s5, s10.
        a.words.extend(vop3(0x310, 4, 10, [V + 2, 4, 0]));
        a.words.extend(vop3(0x129, 5, 12, [V + 3, 5, 10]));
        a.mask(6, 12);
        for vgpr in [4, 5, 6] {
            a.store_v(vgpr);
        }
        // v_subrev_co_u32 v4, vcc, v2, s4 (B.lo - A.lo) ;
        // v_subrev_co_ci_u32 v5, vcc, s5, v3 (A.hi - B.hi - borrow).
        a.words.extend(vop3(0x319, 4, VCC, [V + 2, 4, 0]));
        a.words.push(vop2(0x2A, 5, 5, 3));
        a.mask(6, VCC);
        for vgpr in [4, 5, 6] {
            a.store_v(vgpr);
        }
        // v_cmp_{lt,eq,le,gt,ne,ge}_{u64,i64} s10, v[2:3], s[4:5].
        for base in [0xE0, 0xA0] {
            for pred in 1..=6 {
                a.words.extend(vop3(base + pred, 10, 0, [V + 2, 4, 0]));
                a.mask(7, 10);
                a.store_v(7);
            }
        }
        a.words.push(0xBF81_0000);
        a.words
    }

    /// The lane-local section's readback, by name.
    pub fn lane_expected() -> Vec<(String, u32)> {
        let mut out: Vec<(String, u32)> = Vec::new();
        let mut put = |name: &str, value: u32| out.push((name.to_string(), value));
        for (name, value) in [
            ("s_lshl_b64", A << 36),
            ("s_lshr_b64", A >> 36),
            ("s_ashr_i64", ((A as i64) >> 36) as u64),
        ] {
            put(&format!("{name} lo"), value as u32);
            put(&format!("{name} hi"), (value >> 32) as u32);
            put(&format!("{name} scc"), u32::from(value != 0));
        }
        let field = ((1u64 << 40) - 1) << 12;
        put("s_bfm_b64 lo", field as u32);
        put("s_bfm_b64 hi", (field >> 32) as u32);
        for (label, value) in [("A", A), ("0", 0u64)] {
            put(&format!("s_bcnt1_i32_b64 {label}"), value.count_ones());
            put(
                &format!("s_bcnt1_i32_b64 {label} scc"),
                u32::from(value != 0),
            );
            let scan = |f: fn(u64) -> u32| if value == 0 { u32::MAX } else { f(value) };
            put(&format!("s_ff1_i32_b64 {label}"), scan(u64::trailing_zeros));
            put(
                &format!("s_flbit_i32_b64 {label}"),
                scan(u64::leading_zeros),
            );
            if value != 0 {
                let flipped = value ^ (((value as i64) >> 63) as u64);
                put(
                    &format!("s_flbit_i32_i64 {label}"),
                    if flipped == 0 {
                        u32::MAX
                    } else {
                        flipped.leading_zeros()
                    },
                );
            }
        }
        let (sum, carry) = A.overflowing_add(B);
        put("add64 lo", sum as u32);
        put("add64 hi", (sum >> 32) as u32);
        put("add64 carry", u32::from(carry));
        let (difference, borrow) = A.overflowing_sub(B);
        put("sub64 lo", difference as u32);
        put("sub64 hi", (difference >> 32) as u32);
        put("sub64 borrow", u32::from(borrow));
        let (lo, borrow_lo) = (B as u32).overflowing_sub(A as u32);
        let hi = u64::from((A >> 32) as u32)
            .wrapping_sub(u64::from((B >> 32) as u32))
            .wrapping_sub(u64::from(borrow_lo));
        let borrow_hi = u64::from((B >> 32) as u32) + u64::from(borrow_lo) > (A >> 32);
        put("subrev lo", lo);
        put("subrev hi", hi as u32);
        put("subrev borrow", u32::from(borrow_hi));
        for signed in [false, true] {
            let ordering = if signed {
                (A as i64).cmp(&(B as i64))
            } else {
                A.cmp(&B)
            };
            let ty = if signed { "i64" } else { "u64" };
            use std::cmp::Ordering::*;
            for (pred, value) in [
                ("lt", ordering == Less),
                ("eq", ordering == Equal),
                ("le", ordering != Greater),
                ("gt", ordering == Greater),
                ("ne", ordering != Equal),
                ("ge", ordering != Less),
            ] {
                put(&format!("v_cmp_{pred}_{ty}"), u32::from(value));
            }
        }
        out
    }

    /// The wave-mask section's lane count (wave32, one full wave).
    pub const LANES: u32 = 32;
    /// Dwords the wave-mask section stores into.
    pub const MASK_DWORDS: usize = 3 * LANES as usize + 5;

    /// One wave32 of 32 lanes, `v0` = lane:
    /// - `v4 = 0x1234`; lane 5 is masked off (`s_and_saveexec_b64`), then
    ///   `v_add_co_u32 v4, s10, -1, 1`: active lanes write 0 and carry 1, lane
    ///   5 keeps 0x1234 and its carry bit is 0. `s_bcnt1_i32_b64 s20, exec`
    ///   counts the narrowed mask (31).
    /// - after the restore, `vcc = lane < 20`: `s_bcnt1_i32_b64`,
    ///   `s_ff1_i32_b64`, `s_flbit_i32_b64` of VCC, and `s_ff1_i32_b64` of the
    ///   saved full mask.
    /// - `v_cmpx_lt_u64 v[6:7], v[8:9]` with `(lane, 0) < (16, 0)` keeps lanes
    ///   0..15 for the last store.
    pub fn mask_words() -> Vec<u32> {
        let mut w = vec![
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            vop1(1, 4, 0xFF),
            0x1234,
            vop1(1, 6, V),       // v6 = v0
            vop1(1, 7, 0x80),    // v7 = 0
            vop1(1, 8, 0x90),    // v8 = 16
            vop1(1, 9, 0x80),    // v9 = 0
            vop1(1, 12, 0x80),   // v12 = 0 (the scalar stores' address)
            vop1(1, 13, 0x87),   // v13 = 7
            vopc(0xC5, 0x85, 0), // v_cmp_ne_u32 vcc, 5, v0
            0xBE8C_246A,         // s_and_saveexec_b64 s[12:13], vcc
        ];
        w.extend(vop3(0x30F, 4, 10, [0xC1, 0x81, 0])); // v_add_co_u32 v4, s10, -1, 1
        w.push(sop1(0x10, 20, 126)); // s_bcnt1_i32_b64 s20, exec
        w.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
        w.extend(vop3(0x101, 5, 0, [0x80, 0x81, 10])); // v5 = s10 ? 1 : 0
        w.push(vopc(0xC4, 0x94, 0)); // v_cmp_gt_u32 vcc, 20, v0
        w.push(sop1(0x10, 21, VCC)); // s_bcnt1_i32_b64 s21, vcc
        w.push(sop1(0x14, 22, VCC)); // s_ff1_i32_b64 s22, vcc
        w.push(sop1(0x16, 23, VCC)); // s_flbit_i32_b64 s23, vcc
        w.push(sop1(0x14, 24, 12)); // s_ff1_i32_b64 s24, s[12:13]
        // global_store_dword v1, v4 / v5 (per lane).
        w.extend([0xDC70_8000, 4 << 8 | 1]);
        w.extend([0xDC70_8000 | 4 * LANES, 5 << 8 | 1]);
        for (i, sgpr) in (20..=24).enumerate() {
            w.push(vop1(1, 14, sgpr));
            w.extend([0xDC70_8000 | (8 * LANES + 4 * i as u32), 14 << 8 | 12]);
        }
        w.push(vopc(0xF1, V + 6, 8)); // v_cmpx_lt_u64 v[6:7], v[8:9]
        w.extend([0xDC70_8000 | (8 * LANES + 20), 13 << 8 | 1]);
        w.push(0xBF81_0000);
        w
    }

    /// The wave-mask section's readback; `None` is a dword the program must
    /// not store (the fill stays).
    pub fn mask_expected() -> Vec<(String, Option<u32>)> {
        let mut out = Vec::new();
        for lane in 0..LANES {
            let value = if lane == 5 { 0x1234 } else { 0 };
            out.push((format!("v_add_co_u32 lane {lane}"), Some(value)));
        }
        for lane in 0..LANES {
            out.push((format!("carry lane {lane}"), Some(u32::from(lane != 5))));
        }
        for (name, value) in [
            ("s_bcnt1_i32_b64 exec", LANES - 1),
            ("s_bcnt1_i32_b64 vcc", 20),
            ("s_ff1_i32_b64 vcc", 0),
            ("s_flbit_i32_b64 vcc", 63 - 19),
            ("s_ff1_i32_b64 saved", 0),
        ] {
            out.push((name.to_string(), Some(value)));
        }
        for lane in 0..LANES {
            out.push((
                format!("v_cmpx_lt_u64 lane {lane}"),
                (lane < 16).then_some(7),
            ));
        }
        out
    }
}

#[test]
fn demo_words_match_the_scc_wide_section() {
    let lane = emit("scc_wide_lane_demo", &wide_programs::lane_words(), 2);
    assert_eq!(lane.required_subgroup_size, None);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(&lane.words, &[OUT as u32, (OUT >> 32) as u32], &mut mem);
    let expected = wide_programs::lane_expected();
    let got: Vec<u32> = (0..expected.len() as u64)
        .map(|i| mem[&(OUT + 4 * i)])
        .collect();
    for (i, (want_name, want)) in expected.iter().enumerate() {
        assert_eq!(got[i], *want, "{want_name}");
    }

    let mask_program = build(&wide_programs::mask_words(), false);
    let mask_mod = emit_compute(
        &mask_program,
        &thread_id_io(&mask_program),
        2,
        [wide_programs::LANES, 1, 1],
    )
    .expect("emit mask demo");
    dump_module("scc_wide_mask_demo", &mask_mod.words);
    assert_eq!(mask_mod.required_subgroup_size, Some(wide_programs::LANES));
    let mut mask_mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &mask_mod.words,
        &[OUT as u32, (OUT >> 32) as u32],
        wide_programs::LANES as usize,
        &mut mask_mem,
    );
    for (i, (want_name, want)) in wide_programs::mask_expected().into_iter().enumerate() {
        assert_eq!(
            mask_mem.get(&(OUT + 4 * i as u64)).copied(),
            want,
            "{want_name}"
        );
    }
}

#[test]
fn standalone_single_op_programs_emit_without_missing_literals() {
    // Each case emits a standalone shader containing just one wide op (+ s_endpgm)
    // so every constant its lowering uses must come from the literal pre-pass.
    let cases: [(&str, Vec<u32>, u32); 15] = [
        (
            "standalone_v_add_co_u32",
            vec![
                vop3(0x30F, 0, VCC, [0x81, 0x82, 0])[0],
                vop3(0x30F, 0, VCC, [0x81, 0x82, 0])[1],
                S_ENDPGM,
            ],
            2,
        ),
        (
            "standalone_v_add_co_ci_u32",
            vec![
                vop3(0x128, 0, VCC, [0x81, 0x82, 126])[0],
                vop3(0x128, 0, VCC, [0x81, 0x82, 126])[1],
                S_ENDPGM,
            ],
            2,
        ),
        (
            "standalone_v_sub_co_u32",
            vec![
                vop3(0x310, 0, 2, [0x85, 0x82, 0])[0],
                vop3(0x310, 0, 2, [0x85, 0x82, 0])[1],
                S_ENDPGM,
            ],
            2,
        ),
        (
            "standalone_v_subrev_co_ci_u32",
            vec![
                vop3(0x12A, 0, VCC, [0x82, 0x85, 126])[0],
                vop3(0x12A, 0, VCC, [0x82, 0x85, 126])[1],
                S_ENDPGM,
            ],
            2,
        ),
        (
            "standalone_v_cmp_lt_i64",
            vec![
                vop3(0xA1, 2, 0, [0xC1, 0, 0])[0],
                vop3(0xA1, 2, 0, [0xC1, 0, 0])[1],
                S_ENDPGM,
            ],
            2,
        ),
        (
            "standalone_v_cmpx_ge_u64",
            vec![
                vop3(0xF6, 0, 0, [0x85, 0, 0])[0],
                vop3(0xF6, 0, 0, [0x85, 0, 0])[1],
                S_ENDPGM,
            ],
            2,
        ),
        (
            "standalone_s_lshl_b64",
            vec![sop2(0x1F, 2, 0, 0xA4), S_ENDPGM],
            2,
        ),
        (
            "standalone_s_lshr_b64",
            vec![sop2(0x21, 2, 0, 0xA4), S_ENDPGM],
            2,
        ),
        (
            "standalone_s_ashr_i64",
            vec![sop2(0x23, 2, 0, 0xA4), S_ENDPGM],
            2,
        ),
        (
            "standalone_s_bfm_b64",
            vec![sop2(0x25, 2, 0xA8, 0x8C), S_ENDPGM],
            2,
        ),
        (
            "standalone_s_bcnt1_i32_b64",
            vec![sop1(0x10, 2, 0), S_ENDPGM],
            2,
        ),
        (
            "standalone_s_bcnt1_i32_b64_exec",
            vec![sop1(0x10, 2, 126), S_ENDPGM],
            2,
        ),
        (
            "standalone_s_ff1_i32_b64",
            vec![sop1(0x14, 2, 0), S_ENDPGM],
            2,
        ),
        (
            "standalone_s_flbit_i32_i64",
            vec![sop1(0x18, 2, 0), S_ENDPGM],
            2,
        ),
        (
            "standalone_v_lshlrev_b64",
            vec![
                vop3(0x2FF, 0, 0, [0xA4, 0xC1, 0])[0],
                vop3(0x2FF, 0, 0, [0xA4, 0xC1, 0])[1],
                S_ENDPGM,
            ],
            2,
        ),
    ];
    for (name, words, push) in cases {
        let _ = emit(name, &words, push);
    }
}

#[test]
fn bit_scan_materializes_mixed_wave32_and_wave64_pairs_and_checks_both_dwords() {
    // Wave32: v_add_co_u32 writes a carry mask to s10 while s11 holds an
    // independent integer from s2 (`s_mov_b32 s11, s2`). Both dwords must
    // contribute to `s_bcnt1_i32_b64` and `s_flbit_i32_b64`.
    let mut w32 = vec![
        vop1(1, 0, 0x80),  // v0 = 0
        sop1(0x03, 11, 2), // s11 = s2
    ];
    w32.extend(vop3(0x30F, 4, 10, [0xC1, 0x81, 0])); // v_add_co_u32 v4, s10, -1, 1 (all 32 lanes carry)
    w32.push(sop1(0x10, 6, 10)); // s_bcnt1_i32_b64 s6, s[10:11]
    w32.push(sop1(0x16, 7, 10)); // s_flbit_i32_b64 s7, s[10:11]
    w32.push(vop1(1, 1, 6));
    w32.extend(store(0, 1, 0));
    w32.push(vop1(1, 1, 7));
    w32.extend(store(0, 1, 4));
    w32.push(S_ENDPGM);
    let p32 = build(&w32, false);
    let m32 = emit_compute(&p32, &no_io(), 3, [32, 1, 1]).expect("emit w32 mixed");
    dump_module("wide_mixed_wave32", &m32.words);
    assert_eq!(m32.required_subgroup_size, Some(32));
    assert!(m32.uses_subgroup_ballot);
    for (hi, want_bcnt, want_flbit) in [(0u32, 32u32, 32u32), (1, 33, 31), (0x8000_0003, 35, 0)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &m32.words,
            &[OUT as u32, (OUT >> 32) as u32, hi],
            32,
            &mut mem,
        );
        assert_eq!(
            (mem[&OUT], mem[&(OUT + 4)]),
            (want_bcnt, want_flbit),
            "wave32 hi={hi:#x}"
        );
    }

    // Wave32: an uninitialized high dword beside a carry mask must be refused
    // rather than silently treated as zero.
    let mut w32_undef = Vec::new();
    w32_undef.extend(vop3(0x30F, 4, 10, [0xC1, 0x81, 0]));
    w32_undef.push(sop1(0x10, 6, 10));
    w32_undef.push(S_ENDPGM);
    assert_eq!(
        compute_refusal(&build(&w32_undef, false), 2),
        "operand is not defined"
    );

    // Wave64: s[10:11] receives a full 64-lane compare mask, then s11 is
    // overwritten with s2 (`hi`); and s[12:13] receives a full 64-lane
    // compare mask, then s12 is overwritten with s3 (`lo`).
    let mut w64 = vec![
        vop1(1, 0, 0x80), // v0 = 0
    ];
    w64.extend(vop3(0xC2, 10, 0, [0x80, 0x80, 0])); // v_cmp_eq_u32 s[10:11], 0, 0 (all 64 lanes = 1)
    w64.push(sop1(0x03, 11, 2)); // s_mov_b32 s11, s2 (overwrite high half)
    w64.extend(vop3(0xC2, 12, 0, [0x80, 0x80, 0])); // v_cmp_eq_u32 s[12:13], 0, 0 (all 64 lanes = 1)
    w64.push(sop1(0x03, 12, 3)); // s_mov_b32 s12, s3 (overwrite low half)
    w64.push(sop1(0x10, 6, 10)); // s_bcnt1_i32_b64 s6, s[10:11] -> 32 + popcnt(s2)
    w64.push(sop1(0x10, 7, 12)); // s_bcnt1_i32_b64 s7, s[12:13] -> popcnt(s3) + 32
    w64.push(vop1(1, 1, 6));
    w64.extend(store(0, 1, 0));
    w64.push(vop1(1, 1, 7));
    w64.extend(store(0, 1, 4));
    w64.push(S_ENDPGM);
    let p64 = build(&w64, true);
    let m64 = emit_compute(&p64, &no_io(), 4, [64, 1, 1]).expect("emit w64 mixed");
    dump_module("wide_mixed_wave64", &m64.words);
    assert_eq!(m64.required_subgroup_size, Some(64));
    assert!(m64.uses_subgroup_ballot);
    for (hi, lo) in [(0u32, 0u32), (1, 0xF0F0_0001), (0xFFFF_FFFF, 0x8000_0000)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &m64.words,
            &[OUT as u32, (OUT >> 32) as u32, hi, lo],
            64,
            &mut mem,
        );
        assert_eq!(
            (mem[&OUT], mem[&(OUT + 4)]),
            (32 + hi.count_ones(), lo.count_ones() + 32),
            "wave64 hi={hi:#x} lo={lo:#x}"
        );
    }

    // A mixed pair passed to a 64-bit integer shift or compare stays refused.
    let mut shift_mixed = vec![sop1(0x03, 11, 2)];
    shift_mixed.extend(vop3(0x30F, 4, 10, [0xC1, 0x81, 0]));
    shift_mixed.push(sop2(0x1F, 6, 10, 0x81));
    shift_mixed.push(S_ENDPGM);
    assert_eq!(
        compute_refusal(&build(&shift_mixed, false), 3),
        "raw mask read"
    );
}

#[test]
fn bit_scan_accounts_for_complemented_and_unlaunched_mask_bits() {
    // 1. Full wave32: `s_not_b64 s[12:13], exec` (with dead SCC) flips upper
    // 32 bits to 0xFFFFFFFF (`s[12:13] = 0xFFFFFFFF_00000000`).
    let mut w32_not_exec = vec![
        vop1(1, 0, 0x80),
        sop1(0x08, 12, 126), // s_not_b64 s[12:13], exec
        sop1(0x10, 6, 12),   // s_bcnt1_i32_b64 s6, s[12:13] -> 32
        sop1(0x14, 7, 12),   // s_ff1_i32_b64 s7, s[12:13] -> 32
        sop1(0x16, 8, 12),   // s_flbit_i32_b64 s8, s[12:13] -> 0
        sop1(0x18, 9, 12),   // s_flbit_i32_i64 s9, s[12:13] -> 32
    ];
    for (i, sgpr) in (6..=9).enumerate() {
        w32_not_exec.push(vop1(1, 1, sgpr));
        w32_not_exec.extend(store(0, 1, 4 * i as u32));
    }
    w32_not_exec.push(S_ENDPGM);
    let m_not_exec = emit_compute(&build(&w32_not_exec, false), &no_io(), 2, [32, 1, 1])
        .expect("emit w32 s_not_b64");
    dump_module("wide_w32_not_exec", &m_not_exec.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &m_not_exec.words,
        &[OUT as u32, (OUT >> 32) as u32],
        32,
        &mut mem,
    );
    assert_eq!(
        (0..4).map(|i| mem[&(OUT + 4 * i)]).collect::<Vec<_>>(),
        [32, 32, 0, 32]
    );

    // 2. Full wave32: narrowed EXEC (`lane < s2`) complemented with `s_not_b64`
    // (dead SCC) has 0xFFFFFFFF in bits 32..64 plus !(active) in bits 0..31.
    let mut w32_narrow_not = vec![
        vopc(0xC4, 2, 0),     // v_cmp_gt_u32 vcc, s2, v0
        0xBE8C_246A,          // s_and_saveexec_b64 s[12:13], vcc
        sop1(0x08, 14, 126),  // s_not_b64 s[14:15], exec
        0xBEFE_040C,          // s_mov_b64 exec, s[12:13]
        sop1(0x10, 6, 14),    // s_bcnt1_i32_b64 s6, s[14:15]
        sop1(0x14, 7, 14),    // s_ff1_i32_b64 s7, s[14:15]
        sop1(0x08, 126, 126), // s_not_b64 exec, exec (now 0xFFFFFFFF_00000000)
        sop1(0x10, 8, 126),   // s_bcnt1_i32_b64 s8, exec -> 32
        sop1(0x08, VCC, 126), // s_not_b64 vcc, exec (now 0x00000000_FFFFFFFF)
        0xBEFE_040C,          // s_mov_b64 exec, s[12:13]
        sop1(0x10, 9, VCC),   // s_bcnt1_i32_b64 s9, vcc -> 32
        vop1(1, 1, 0x80),
    ];
    for (i, sgpr) in (6..=9).enumerate() {
        w32_narrow_not.push(vop1(1, 2, sgpr));
        w32_narrow_not.extend(store(1, 2, 4 * i as u32));
    }
    w32_narrow_not.push(S_ENDPGM);
    let p_narrow = build(&w32_narrow_not, false);
    let m_narrow = emit_compute(&p_narrow, &thread_id_io(&p_narrow), 3, [32, 1, 1])
        .expect("emit w32 narrow not");
    dump_module("wide_w32_narrow_not", &m_narrow.words);
    for active in [0u32, 5, 32] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &m_narrow.words,
            &[OUT as u32, (OUT >> 32) as u32, active],
            32,
            &mut mem,
        );
        assert_eq!(
            (0..4).map(|i| mem[&(OUT + 4 * i)]).collect::<Vec<_>>(),
            [64 - active, active, 32, 32],
            "active={active}"
        );
    }

    // 3. Full wave32: `s_not_b64 s[14:15], vcc` after a `vcc_lo`-only compare
    // leaves `s15` unknown -> refused ("unlaunched mask bits"); masking with
    // `exec` (`s_andn2_b64 s[14:15], exec, vcc`) keeps upper bits zero.
    let w32_not_vcc = [
        vopc(0xC4, 2, 0),    // v_cmp_gt_u32 vcc, s2, v0
        sop1(0x08, 14, VCC), // s_not_b64 s[14:15], vcc
        sop1(0x10, 6, 14),   // s_bcnt1_i32_b64 s6, s[14:15]
        S_ENDPGM,
    ];
    let p_not_vcc = build(&w32_not_vcc, false);
    let err = emit_compute(&p_not_vcc, &thread_id_io(&p_not_vcc), 3, [32, 1, 1]).unwrap_err();
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "unlaunched mask bits",
                ..
            }
        ),
        "got {err:?}"
    );

    let mut w32_andn2 = vec![
        vopc(0xC4, 2, 0),         // v_cmp_gt_u32 vcc, s2, v0
        sop2(0x15, 14, 126, VCC), // s_andn2_b64 s[14:15], exec, vcc
        sop1(0x10, 6, 14),        // s_bcnt1_i32_b64 s6, s[14:15]
        vop1(1, 1, 0x80),
        vop1(1, 2, 6),
    ];
    w32_andn2.extend(store(1, 2, 0));
    w32_andn2.push(S_ENDPGM);
    let p_andn2 = build(&w32_andn2, false);
    let m_andn2 =
        emit_compute(&p_andn2, &thread_id_io(&p_andn2), 3, [32, 1, 1]).expect("emit w32 andn2");
    dump_module("wide_w32_andn2_vcc", &m_andn2.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &m_andn2.words,
        &[OUT as u32, (OUT >> 32) as u32, 9],
        32,
        &mut mem,
    );
    assert_eq!(mem[&OUT], 23);

    // 4. Partial wave32 `[4, 1, 1]` and partial wave64 `[40, 1, 1]`: a
    // complemented mask sets unlaunched lane bits and must be refused, while
    // `v_add_co_u32` + `s_andn2_b64` zero unlaunched lanes and succeed.
    let err_p32 = emit_compute(&build(&w32_not_exec, false), &no_io(), 2, [4, 1, 1]).unwrap_err();
    assert!(
        matches!(
            err_p32,
            ShaderError::Unsupported {
                what: "unlaunched mask bits",
                ..
            }
        ),
        "got {err_p32:?}"
    );
    let w64_not_exec = [
        sop1(0x08, 12, 126), // s_not_b64 s[12:13], exec
        sop1(0x10, 6, 12),   // s_bcnt1_i32_b64 s6, s[12:13]
        S_ENDPGM,
    ];
    let err_p64 = emit_compute(&build(&w64_not_exec, true), &no_io(), 2, [40, 1, 1]).unwrap_err();
    assert!(
        matches!(
            err_p64,
            ShaderError::Unsupported {
                what: "unlaunched mask bits",
                ..
            }
        ),
        "got {err_p64:?}"
    );

    let mut p32_carry = Vec::new();
    p32_carry.extend(vop3(0x30F, 4, VCC, [0xC1, 0x81, 0])); // v_add_co_u32 v4, vcc, -1, 1
    p32_carry.push(sop1(0x10, 6, VCC)); // s_bcnt1_i32_b64 s6, vcc -> 4
    p32_carry.push(sop2(0x15, 14, 126, VCC)); // s_andn2_b64 s[14:15], exec, vcc
    p32_carry.push(sop1(0x10, 7, 14)); // s_bcnt1_i32_b64 s7, s[14:15] -> 0
    p32_carry.push(vop1(1, 1, 0x80));
    p32_carry.push(vop1(1, 2, 6));
    p32_carry.extend(store(1, 2, 0));
    p32_carry.push(vop1(1, 2, 7));
    p32_carry.extend(store(1, 2, 4));
    p32_carry.push(S_ENDPGM);
    let m_p32 = emit_compute(&build(&p32_carry, false), &no_io(), 2, [4, 1, 1])
        .expect("emit partial w32 carry");
    dump_module("wide_partial_w32_carry", &m_p32.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(&m_p32.words, &[OUT as u32, (OUT >> 32) as u32], 4, &mut mem);
    assert_eq!((mem[&OUT], mem[&(OUT + 4)]), (4, 0));
}

/// `s_xor_b64` over ordinary integer pairs: `D = S0 ^ S1` over both
/// dwords and `SCC = (D != 0)`, read back through the `s_cselect_b32`
/// sentinel in `scalar_pair_program` (#358).
#[test]
fn scalar_xor_b64_of_integer_pairs_matches_the_isa_and_sets_scc() {
    let module = emit(
        "s_xor_b64_int",
        &scalar_pair_program(sop2(0x13, 6, 2, 4)),
        6,
    );
    for a in PAIRS {
        for b in PAIRS {
            let got = run(
                &module,
                &[a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32],
                3,
            );
            let want = a ^ b;
            assert_eq!(
                got,
                [want as u32, (want >> 32) as u32, u32::from(want != 0)],
                "s_xor_b64_int {a:#x} ^ {b:#x}"
            );
        }
    }
    // An inline integer source is the sign-extended 64-bit operand:
    // xor with -1 flips every bit.
    let module = emit(
        "s_xor_b64_imm",
        &scalar_pair_program(sop2(0x13, 6, 0xC1, 2)),
        4,
    );
    for b in PAIRS {
        let got = run(&module, &[b as u32, (b >> 32) as u32], 3);
        let want = !b;
        assert_eq!(
            got,
            [want as u32, (want >> 32) as u32, u32::from(want != 0)],
            "s_xor_b64_imm -1 ^ {b:#x}"
        );
    }
    let tail = |first: u32, lit: Option<u32>| {
        let mut words = vec![sop2(0x13, 6, first, 2)];
        words.extend(lit);
        words.extend([sop2(0x0A, 8, 0x81, 0x80), vop1(1, 0, 0x80), vop1(1, 1, 6)]);
        words.extend(store(0, 1, 0));
        words.push(S_ENDPGM);
        words
    };
    // A 32-bit literal has no 64-bit integer meaning here.
    assert_eq!(
        compute_refusal(&build(&tail(255, Some(0x1234_5678)), false), 4),
        "64-bit literal"
    );
    // Integer-pair `s_xor_b64` into EXEC lowers as a per-lane integer mask (#491).
    let mut dest_exec = vec![
        sop1(0x04, 6, 126),
        vop1(1, 1, 128),
        sop2(0x13, 126, 2, 4), // s_xor_b64 exec, s[2:3], s[4:5]
        vop1(1, 1, 129),
        sop1(0x04, 126, 6),
        0x3400_0082,
    ];
    dest_exec.extend(store(0, 1, 0));
    dest_exec.push(S_ENDPGM);
    for wave64 in [false, true] {
        let lanes = if wave64 { 64 } else { 32 };
        let prog = build(&dest_exec, wave64);
        let m = emit_compute(&prog, &thread_id_io(&prog), 6, [lanes, 1, 1])
            .expect("s_xor_b64 exec (#491)");
        dump_module(&format!("wide_s_xor_b64_exec_w64_{wave64}"), &m.words);
        let a = 0x0F0F_0F0F_AAAA_5555_u64;
        let b = 0xFF00_FF00_0F0F_0F0F_u64;
        let want_mask = a ^ b;
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &m.words,
            &[
                OUT as u32,
                (OUT >> 32) as u32,
                a as u32,
                (a >> 32) as u32,
                b as u32,
                (b >> 32) as u32,
            ],
            lanes as usize,
            &mut mem,
        );
        for l in 0..lanes {
            assert_eq!(
                mem.get(&(OUT + 4 * u64::from(l))).copied(),
                Some(u32::from((want_mask >> l) & 1 != 0)),
                "s_xor_b64 exec w64={wave64} lane {l}"
            );
        }
    }
    // Unbound VCC input stays refused by `"s_xor_b64"`, and defined EXEC
    // mixed with an integer pair with a live SCC in a partial/wave32 wave
    // refuses `"scc after arithmetic"` (#416).
    assert_eq!(
        compute_refusal(&build(&tail(VCC, None), false), 4),
        "s_xor_b64"
    );
    assert_eq!(
        compute_refusal(&build(&tail(126, None), false), 4),
        "scc after arithmetic"
    );
    // The whole-mask flag is not a pair.
    assert_eq!(
        compute_refusal(&build(&tail(251, None), false), 4),
        "raw mask write"
    );
}

/// `s_cselect_b64` over integer pairs: `D = SCC ? S0 : S1` per dword,
/// SCC itself unchanged for the sentinel that follows (#358).
#[test]
fn scalar_cselect_b64_of_integer_pairs_selects_on_scc() {
    // s_and_b32 s8, s6, s6 sets SCC from the flag operand s6 (push layout:
    // s[2:3] = A, s[4:5] = B, s6 = flag).
    let mut words = vec![
        sop2(0x0E, 8, 6, 6),
        sop2(0x0B, 10, 2, 4),
        sop2(0x0A, 12, 0x81, 0x80), // SCC sentinel, proves SCC survives
        vop1(1, 0, 0x80),
        vop1(1, 1, 10),
    ];
    words.extend(store(0, 1, 0));
    words.push(vop1(1, 1, 11));
    words.extend(store(0, 1, 4));
    words.push(vop1(1, 1, 12));
    words.extend(store(0, 1, 8));
    words.push(S_ENDPGM);
    let module = emit("s_cselect_b64_int", &words, 7);
    for a in PAIRS {
        for b in PAIRS {
            for flag in [0u32, 1, 2, 0xFFFF_FFFF] {
                let got = run(
                    &module,
                    &[a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32, flag],
                    3,
                );
                let want = if flag != 0 { a } else { b };
                assert_eq!(
                    got,
                    [want as u32, (want >> 32) as u32, u32::from(flag != 0)],
                    "s_cselect_b64_int flag={flag} a={a:#x} b={b:#x}"
                );
            }
        }
    }
    // An inline integer source (-1) is the sign-extended pair.
    let mut words = vec![
        sop2(0x0E, 8, 4, 4),
        sop2(0x0B, 10, 0xC1, 2),
        vop1(1, 0, 0x80),
        vop1(1, 1, 10),
    ];
    words.extend(store(0, 1, 0));
    words.push(vop1(1, 1, 11));
    words.extend(store(0, 1, 4));
    words.push(S_ENDPGM);
    let module = emit("s_cselect_b64_imm", &words, 5);
    for b in PAIRS {
        for flag in [0u32, 1] {
            let got = run(&module, &[b as u32, (b >> 32) as u32, flag], 2);
            let want = if flag != 0 { u64::MAX } else { b };
            assert_eq!(
                got,
                [want as u32, (want >> 32) as u32],
                "s_cselect_b64_imm flag={flag} b={b:#x}"
            );
        }
    }
    let refusal = |words: &[u32]| compute_refusal(&build(words, false), 7);
    let head = [sop2(0x0E, 8, 6, 6)];
    // A mask/integer mix.
    let mut mixed = head.to_vec();
    mixed.extend([sop2(0x0B, 10, VCC, 4), S_ENDPGM]);
    assert_eq!(refusal(&mixed), "mask operand mix");
    // Integer-pair `s_cselect_b64` into EXEC lowers as per-lane bool select (#491);
    // into VCC it lowers as scalar pair (#486).
    let mut dest_exec = vec![
        sop1(0x04, 8, 126),
        vop1(1, 1, 128),
        sop2(0x0E, 10, 6, 6),  // sets SCC = (s6 != 0)
        sop2(0x0B, 126, 2, 4), // s_cselect_b64 exec, s[2:3], s[4:5]
        vop1(1, 1, 129),
        sop1(0x04, 126, 8),
        0x3400_0082,
    ];
    dest_exec.extend(store(0, 1, 0));
    dest_exec.push(S_ENDPGM);
    for wave64 in [false, true] {
        let lanes = if wave64 { 64 } else { 32 };
        let prog = build(&dest_exec, wave64);
        let m = emit_compute(&prog, &thread_id_io(&prog), 7, [lanes, 1, 1])
            .expect("s_cselect_b64 exec (#491)");
        dump_module(&format!("wide_s_cselect_b64_exec_w64_{wave64}"), &m.words);
        let a = 0x1111_0000_0000_000F_u64;
        let b = 0xFFFF_0000_0000_00F0_u64;
        for flag in [0u32, 1] {
            let want_mask = if flag != 0 { a } else { b };
            let mut mem = std::collections::BTreeMap::new();
            eval_spirv_wave(
                &m.words,
                &[
                    OUT as u32,
                    (OUT >> 32) as u32,
                    a as u32,
                    (a >> 32) as u32,
                    b as u32,
                    (b >> 32) as u32,
                    flag,
                ],
                lanes as usize,
                &mut mem,
            );
            for l in 0..lanes {
                assert_eq!(
                    mem.get(&(OUT + 4 * u64::from(l))).copied(),
                    Some(u32::from((want_mask >> l) & 1 != 0)),
                    "s_cselect_b64 exec w64={wave64} flag={flag} lane {l}"
                );
            }
        }
    }
    let mut dest_vcc = head.to_vec();
    dest_vcc.extend([sop2(0x0B, VCC, 2, 4), S_ENDPGM]);
    emit_compute(&build(&dest_vcc, false), &no_io(), 7, [1, 1, 1])
        .expect("s_cselect_b64 vcc (#486)");
    // A 32-bit literal source.
    let mut lit = head.to_vec();
    lit.extend([sop2(0x0B, 10, 255, 4), 0x1234_5678, S_ENDPGM]);
    assert_eq!(refusal(&lit), "64-bit literal");
    // The whole-mask flag is not a pair.
    let mut flag = head.to_vec();
    flag.extend([sop2(0x0B, 10, 251, 4), S_ENDPGM]);
    assert_eq!(refusal(&flag), "mask flag operand");
    // In wave64, a pair starting at VCC's high dword is not a whole mask.
    assert_eq!(
        compute_refusal(
            &build(&[head[0], sop2(0x0B, 10, VCC + 1, VCC), S_ENDPGM], true),
            7
        ),
        "s_cselect_b64"
    );
}

/// `s_cselect_b64` between wave-mask pairs selects the per-lane boolean
/// on SCC, into a saved pair or into EXEC itself (#358).
#[test]
fn scalar_cselect_b64_of_wave_masks_selects_on_scc() {
    // `s_cmp_lg_u32 s2, 0` (SOPC 7): SCC = flag != 0, s2 the push flag.
    const CMP_LG_S2: u32 = 0xBF07_8002;
    // Saved-pair destination, observed through a saveexec bracket:
    // v1 preset 0 becomes 1 exactly on the selected mask's lanes.
    let words = [
        vop1(1, 1, 0x80),   // v1 = 0
        vopc(0xC5, 130, 0), // v_cmp_ne_u32 vcc, 2, v0
        CMP_LG_S2,
        sop2(0x0B, 12, 126, VCC), // s_cselect_b64 s[12:13], exec, vcc
        sop1(0x24, 14, 12),       // s_and_saveexec_b64 s[14:15], s[12:13]
        vop1(1, 1, 0x81),         // v1 = 1 under the selected mask
        0xBEFE_040E,              // s_mov_b64 exec, s[14:15]
        0x3400_0082,              // v_lshlrev_b32 v0, 2, v0
        0xDC70_8000,
        0x0000_0100,
        S_ENDPGM,
    ];
    let program = build(&words, false);
    assert_eq!(program.blocks[0].insts[3].name(), "s_cselect_b64");
    let module = emit_compute(&program, &thread_id_io(&program), 3, [32, 1, 1]).expect("emit");
    dump_module("cselect_b64_mask_saved", &module.words);
    for flag in [0u32, 1] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, flag],
            4,
            &mut mem,
        );
        let want: Vec<u32> = (0..4)
            .map(|lane| u32::from(flag != 0 || lane != 2))
            .collect();
        let got: Vec<u32> = (0..4).map(|lane| mem[&(OUT + 4 * lane)]).collect();
        assert_eq!(got, want, "saved-pair cselect flag={flag}");
    }
    // EXEC destination: the selected mask is EXEC for the next write;
    // the entry mask is saved first and restored before the store, so a
    // masked-off lane's kept 0 is read back too.
    let words = [
        vop1(1, 1, 0x80),
        vopc(0xC5, 130, 0),
        CMP_LG_S2,
        sop1(0x04, 14, 126),       // s_mov_b64 s[14:15], exec
        sop2(0x0B, 126, 126, VCC), // s_cselect_b64 exec, exec, vcc
        vop1(1, 1, 0x81),
        sop1(0x04, 126, 14), // s_mov_b64 exec, s[14:15]
        0x3400_0082,
        0xDC70_8000,
        0x0000_0100,
        S_ENDPGM,
    ];
    let program = build(&words, false);
    let module = emit_compute(&program, &thread_id_io(&program), 3, [32, 1, 1]).expect("emit");
    dump_module("cselect_b64_mask_exec", &module.words);
    for flag in [0u32, 1] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, flag],
            4,
            &mut mem,
        );
        let want: Vec<u32> = (0..4)
            .map(|lane| u32::from(flag != 0 || lane != 2))
            .collect();
        let got: Vec<u32> = (0..4).map(|lane| mem[&(OUT + 4 * lane)]).collect();
        assert_eq!(got, want, "exec cselect flag={flag}");
    }
    // A mask-form `s_xor_b64` with a live SCC: exec ^ exec is the empty
    // mask, so the sentinel reads 0.
    let words = [
        sop2(0x13, 12, 126, 126),  // s_xor_b64 s[12:13], exec, exec
        sop2(0x0A, 8, 0x81, 0x80), // s_cselect_b32 s8, 1, 0
        vop1(1, 0, 0x80),
        vop1(1, 1, 8),
        0xDC70_8000,
        0x0000_0100,
        S_ENDPGM,
    ];
    let program = build(&words, false);
    let module = emit_compute(&program, &no_io(), 2, [32, 1, 1]).expect("emit");
    dump_module("xor_b64_mask_scc", &module.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &module.words,
        &[OUT as u32, (OUT >> 32) as u32],
        4,
        &mut mem,
    );
    assert_eq!(mem[&OUT], 0, "mask xor SCC sentinel");
}

#[test]
fn v_lshrrev_b64_matches_rdna2_across_shifts_and_exec() {
    let store_pair = |w: &mut Vec<u32>, idx: u32| {
        w.extend([vop1(1, 10, 0x80)]);
        w.extend(store(10, 4, 4 * idx));
        w.extend(store(10, 5, 4 * (idx + 1)));
    };
    // A VGPR amount, an SGPR pair as the value, and inline amounts 0, -1
    // (63), 31 and 32.
    let mut w = vec![
        vop1(1, 1, 4), // v1 = s4 (shift amount)
        vop1(1, 2, 2), // v2 = s2 (lo)
        vop1(1, 3, 3), // v3 = s3 (hi)
    ];
    let forms = [
        [V + 1, V + 2, 0],
        [V + 1, 2, 0],
        [0x80, V + 2, 0],
        [0xC1, V + 2, 0],
        [0x9F, V + 2, 0],
        [0xA0, V + 2, 0],
    ];
    for (i, src) in (0..).zip(forms) {
        w.extend(vop3(0x300, 4, 0, src));
        store_pair(&mut w, 2 * i);
    }
    w.push(S_ENDPGM);
    let module = emit("v_lshrrev_b64_scalar", &w, 5);
    let val: u64 = 0x89AB_CDEF_0123_4567;
    for shift in [0u32, 1, 31, 32, 33, 63, 64, 65, 96, u32::MAX] {
        let got = run(&module, &[val as u32, (val >> 32) as u32, shift], 12);
        for (i, amount) in [shift, shift, 0, 63, 31, 32].into_iter().enumerate() {
            let shifted = val >> (amount & 63);
            assert_eq!(
                (got[2 * i], got[2 * i + 1]),
                (shifted as u32, (shifted >> 32) as u32),
                "shift={shift} form={i}"
            );
        }
    }

    // Lane 1 is off and keeps (0x1111_1111, 0x2222_2222).
    let [ex0, ex1] = vop3(0x300, 4, 0, [0x90, V + 2, 0]); // shift by 16
    let exec_words = [
        vop1(1, 2, 0xFF),
        0x1234_5678,
        vop1(1, 3, 0xFF),
        0x9ABC_DEF0,
        vop1(1, 4, 0xFF),
        0x1111_1111,
        vop1(1, 5, 0xFF),
        0x2222_2222,
        vopc(0xC2, 0x80, 0), // v_cmp_eq_u32 vcc, 0, v0
        0xBE8C_246A,         // s_and_saveexec_b64 s[12:13], vcc
        ex0,
        ex1,
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x3402_0083, // v_lshlrev_b32 v1, 3, v0 (8 * lane)
        store(1, 4, 0)[0],
        store(1, 4, 0)[1],
        store(1, 5, 4)[0],
        store(1, 5, 4)[1],
        S_ENDPGM,
    ];
    let program = build(&exec_words, false);
    let module = emit_compute(&program, &thread_id_io(&program), 2, [2, 1, 1]).expect("emit");
    dump_module("v_lshrrev_b64_exec", &module.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &module.words,
        &[OUT as u32, (OUT >> 32) as u32],
        2,
        &mut mem,
    );
    let shifted = 0x9ABC_DEF0_1234_5678u64 >> 16;
    assert_eq!(mem[&OUT], shifted as u32);
    assert_eq!(mem[&(OUT + 4)], (shifted >> 32) as u32);
    assert_eq!(mem[&(OUT + 8)], 0x1111_1111);
    assert_eq!(mem[&(OUT + 12)], 0x2222_2222);
}

#[test]
fn v_lshlrev_b64_matches_rdna2_across_shifts_overlaps_and_exec() {
    let store_pair = |w: &mut Vec<u32>, vreg: u32, idx: u32| {
        w.extend([vop1(1, 10, 0x80)]);
        w.extend(store(10, vreg, 4 * idx));
        w.extend(store(10, vreg + 1, 4 * (idx + 1)));
    };
    let [sh_vgpr0, sh_vgpr1] = vop3(0x2FF, 4, 0, [V + 1, V + 2, 0]);
    let [sh_sgpr0, sh_sgpr1] = vop3(0x2FF, 4, 0, [V + 1, 2, 0]);
    let [sh_zero0, sh_zero1] = vop3(0x2FF, 4, 0, [V + 1, 0x80, 0]);
    let [sh_neg0, sh_neg1] = vop3(0x2FF, 4, 0, [V + 1, 0xC1, 0]);
    let [sh_42_0, sh_42_1] = vop3(0x2FF, 4, 0, [V + 1, 0xAA, 0]);
    // Overlapping v[2:3], v1, v[2:3] and v[3:4], v1, v[2:3]
    let [sh_ov0, sh_ov1] = vop3(0x2FF, 2, 0, [V + 1, V + 2, 0]);
    let [sh_ov2, sh_ov3] = vop3(0x2FF, 3, 0, [V + 1, V + 2, 0]);

    let mut w = vec![
        vop1(1, 1, 4), // v1 = s4 (shift amount)
        vop1(1, 2, 2), // v2 = s2 (lo)
        vop1(1, 3, 3), // v3 = s3 (hi)
        sh_vgpr0,
        sh_vgpr1,
    ];
    store_pair(&mut w, 4, 0);
    w.extend([sh_sgpr0, sh_sgpr1]);
    store_pair(&mut w, 4, 2);
    w.extend([sh_zero0, sh_zero1]);
    store_pair(&mut w, 4, 4);
    w.extend([sh_neg0, sh_neg1]);
    store_pair(&mut w, 4, 6);
    w.extend([sh_42_0, sh_42_1]);
    store_pair(&mut w, 4, 8);
    // Overlap tests starting from fresh v2=s2, v3=s3
    w.extend([sh_ov0, sh_ov1]);
    store_pair(&mut w, 2, 10);
    w.extend([vop1(1, 2, 2), vop1(1, 3, 3), sh_ov2, sh_ov3]);
    store_pair(&mut w, 3, 12);
    w.push(S_ENDPGM);

    let module = emit("v_lshlrev_b64_scalar", &w, 5);
    let val: u64 = 0x89AB_CDEF_0123_4567;
    for shift in [0u32, 1, 31, 32, 33, 63, 64, 65, 96, u32::MAX] {
        let got = run(&module, &[val as u32, (val >> 32) as u32, shift], 14);
        let s = shift & 63;
        let expect = |v: u64, slot: usize| {
            let shifted = v.wrapping_shl(s);
            assert_eq!(got[slot], shifted as u32, "shift={shift} lo slot={slot}");
            assert_eq!(
                got[slot + 1],
                (shifted >> 32) as u32,
                "shift={shift} hi slot={slot}"
            );
        };
        expect(val, 0);
        expect(val, 2);
        expect(0, 4);
        expect(u64::MAX, 6);
        expect(42, 8);
        expect(val, 10);
        expect(val, 12);
    }

    // EXEC masking: lane 0 active writes v[4:5], lane 1 masked off preserves sentinel (0x1111, 0x2222).
    let [sh_ex0, sh_ex1] = vop3(0x2FF, 4, 0, [0x90, V + 2, 0]); // shift by 16
    let exec_words = [
        vop1(1, 2, 0xFF),
        0x1234_5678,
        vop1(1, 3, 0xFF),
        0x9ABC_DEF0,
        vop1(1, 4, 0xFF),
        0x1111_1111,
        vop1(1, 5, 0xFF),
        0x2222_2222,
        vopc(0xC2, 0x80, 0), // v_cmp_eq_u32 vcc, 0, v0
        0xBE8C_246A,         // s_and_saveexec_b64 s[12:13], vcc
        sh_ex0,
        sh_ex1,
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x3402_0083, // v_lshlrev_b32 v1, 3, v0 (8 * lane)
        store(1, 4, 0)[0],
        store(1, 4, 0)[1],
        store(1, 5, 4)[0],
        store(1, 5, 4)[1],
        S_ENDPGM,
    ];
    let exec_prog = build(&exec_words, false);
    let exec_mod = emit_compute(&exec_prog, &thread_id_io(&exec_prog), 2, [2, 1, 1]).expect("emit");
    dump_module("v_lshlrev_b64_exec", &exec_mod.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &exec_mod.words,
        &[OUT as u32, (OUT >> 32) as u32],
        2,
        &mut mem,
    );
    let shifted = 0x9ABC_DEF0_1234_5678u64 << 16;
    assert_eq!(mem[&OUT], shifted as u32);
    assert_eq!(mem[&(OUT + 4)], (shifted >> 32) as u32);
    assert_eq!(mem[&(OUT + 8)], 0x1111_1111);
    assert_eq!(mem[&(OUT + 12)], 0x2222_2222);
}

#[test]
fn vop3b_carry_clamp_saturates_vdst_and_preserves_true_carry_borrow() {
    let vop3_clamp = |op: u32, vdst: u32, sdst: u32, src: [u32; 3]| -> [u32; 2] {
        let mut p = vop3(op, vdst, sdst, src);
        p[0] |= 1 << 15;
        p
    };
    let mut w = vec![vop1(1, 1, 2), vop1(1, 2, 3), vop1(1, 10, 0x80)];
    let store_res_and_mask = |w: &mut Vec<u32>, vreg: u32, mask: u32, idx: u32| {
        w.extend(store(10, vreg, 4 * idx));
        w.extend(mask_to_vgpr(9, mask));
        w.extend(store(10, 9, 4 * (idx + 1)));
    };
    // 0: v_add_co_u32 clamp
    w.extend(vop3_clamp(0x30F, 4, VCC, [V + 1, V + 2, 0]));
    store_res_and_mask(&mut w, 4, VCC, 0);
    // 1: v_add_co_ci_u32 clamp (cin from VCC above)
    w.extend(vop3_clamp(0x128, 4, 10, [V + 1, V + 2, VCC]));
    store_res_and_mask(&mut w, 4, 10, 2);
    // 2: v_sub_co_u32 clamp
    w.extend(vop3_clamp(0x310, 4, VCC, [V + 1, V + 2, 0]));
    store_res_and_mask(&mut w, 4, VCC, 4);
    // 3: v_sub_co_ci_u32 clamp (bin from VCC above)
    w.extend(vop3_clamp(0x129, 4, 10, [V + 1, V + 2, VCC]));
    store_res_and_mask(&mut w, 4, 10, 6);
    // 4: v_subrev_co_u32 clamp
    w.extend(vop3_clamp(0x319, 4, VCC, [V + 1, V + 2, 0]));
    store_res_and_mask(&mut w, 4, VCC, 8);
    // 5: v_subrev_co_ci_u32 clamp (bin from VCC above)
    w.extend(vop3_clamp(0x12A, 4, 10, [V + 1, V + 2, VCC]));
    store_res_and_mask(&mut w, 4, 10, 10);
    w.push(S_ENDPGM);

    let module = emit("vop3b_carry_clamp", &w, 4);
    for (a, b) in [
        (0xFFFF_FFFEu32, 1u32), // a+b wraps=false, a+b+0=u32::MAX; a-b no borrow
        (0xFFFF_FFFFu32, 1u32), // a+b carries=true (saturates to MAX), a+b+1 carries=true
        (5u32, 10u32),          // a-b borrows=true (saturates to 0), b-a no borrow
        (10u32, 10u32),         // a-b no borrow, then -0 no borrow; b-a no borrow
        (10u32, 20u32),         // a-b borrows -> cin=1 -> subrev(10,20,1)=20-10-1=9
        (0u32, 0u32),           // no carry/borrow anywhere
    ] {
        let got = run(&module, &[a, b], 12);
        let (sum, c0) = a.overflowing_add(b);
        let sat_add = if c0 { u32::MAX } else { sum };
        let (sum_ci, c1a) = a.overflowing_add(b);
        let (sum_ci, c1b) = sum_ci.overflowing_add(u32::from(c0));
        let c1 = c1a || c1b;
        let sat_add_ci = if c1 { u32::MAX } else { sum_ci };

        let (diff, b0) = a.overflowing_sub(b);
        let sat_sub = if b0 { 0 } else { diff };
        let (diff_ci, b1a) = a.overflowing_sub(b);
        let (diff_ci, b1b) = diff_ci.overflowing_sub(u32::from(b0));
        let b1 = b1a || b1b;
        let sat_sub_ci = if b1 { 0 } else { diff_ci };

        let (rdiff, rb0) = b.overflowing_sub(a);
        let sat_rsub = if rb0 { 0 } else { rdiff };
        let (rdiff_ci, rb1a) = b.overflowing_sub(a);
        let (rdiff_ci, rb1b) = rdiff_ci.overflowing_sub(u32::from(rb0));
        let rb1 = rb1a || rb1b;
        let sat_rsub_ci = if rb1 { 0 } else { rdiff_ci };

        assert_eq!(got[0], sat_add, "add a={a:#x} b={b:#x}");
        assert_eq!(got[1], u32::from(c0), "add carry a={a:#x} b={b:#x}");
        assert_eq!(got[2], sat_add_ci, "add_ci a={a:#x} b={b:#x}");
        assert_eq!(got[3], u32::from(c1), "add_ci carry a={a:#x} b={b:#x}");
        assert_eq!(got[4], sat_sub, "sub a={a:#x} b={b:#x}");
        assert_eq!(got[5], u32::from(b0), "sub borrow a={a:#x} b={b:#x}");
        assert_eq!(got[6], sat_sub_ci, "sub_ci a={a:#x} b={b:#x}");
        assert_eq!(got[7], u32::from(b1), "sub_ci borrow a={a:#x} b={b:#x}");
        assert_eq!(got[8], sat_rsub, "subrev a={a:#x} b={b:#x}");
        assert_eq!(got[9], u32::from(rb0), "subrev borrow a={a:#x} b={b:#x}");
        assert_eq!(got[10], sat_rsub_ci, "subrev_ci a={a:#x} b={b:#x}");
        assert_eq!(
            got[11],
            u32::from(rb1),
            "subrev_ci borrow a={a:#x} b={b:#x}"
        );
    }
}

#[test]
fn carry_in_sdwa_and_clamp_match_rdna2() {
    #[allow(clippy::too_many_arguments)]
    const fn sdwa_ext(
        src0: u32,
        s0: bool,
        src0_sel: u32,
        src0_sext: bool,
        src1_sel: u32,
        src1_sext: bool,
        dst_sel: u32,
        dst_unused: u32,
        clamp: bool,
    ) -> u32 {
        src0 | (dst_sel << 8)
            | (dst_unused << 11)
            | ((clamp as u32) << 13)
            | (src0_sel << 16)
            | ((src0_sext as u32) << 19)
            | ((s0 as u32) << 23)
            | (src1_sel << 24)
            | ((src1_sext as u32) << 27)
    }

    // 1. Positive execution: v_{add,sub,subrev}_co_ci_u32_sdwa with src_sel, sext,
    //    dst_sel, dst_unused (PAD/SEXT/PRESERVE), and clamp=1 preserving true VCC.
    let mut w = vec![
        vop1(1, 1, 2),       // v1 = s2
        vop1(1, 2, 3),       // v2 = s3
        vop1(1, 3, 0x80),    // v3 = 0
        vop1(1, 0, 0x80),    // v0 = 0
        vopc(0xC5, 4, 3),    // v_cmp_ne_u32 vcc, s4, v3 (cin = (s4 != 0))
        // 0..1: v_add_co_ci_u32_sdwa v4, v1, v2 src0_sel:BYTE_1 src1_sel:WORD_1 dst_sel:BYTE_0 dst_unused:SEXT
        vop1(1, 4, 0xFF),
        0x1122_3344,
        vop2(0x28, 4, 0xF9, 2),
        sdwa_ext(1, false, 1, false, 5, false, 0, 1, false),
    ];
    w.extend(mask_to_vgpr(5, VCC));
    w.extend(store(0, 4, 0));
    w.extend(store(0, 5, 4));

    // 2..3: v_add_co_ci_u32_sdwa clamp=1 with BYTE_0 + PRESERVE, plus true carry in VCC!
    w.extend([
        vop1(1, 6, 0xFF),
        0xAABB_CCDD,
        vopc(0xC5, 4, 3), // reset vcc = cin
        vop2(0x28, 6, 0xF9, 2), // add DWORD+DWORD clamp=1 -> BYTE_1 PRESERVE
        sdwa_ext(1, false, 6, false, 6, false, 1, 2, true),
    ]);
    w.extend(mask_to_vgpr(7, VCC));
    w.extend(store(0, 6, 8));
    w.extend(store(0, 7, 12));

    // 4..5: v_sub_co_ci_u32_sdwa sext(BYTE_0) - WORD_0 -> WORD_0 PAD clamp=1
    w.extend([
        vopc(0xC5, 4, 3),
        vop2(0x29, 8, 0xF9, 2),
        sdwa_ext(1, false, 0, true, 4, false, 4, 0, true),
    ]);
    w.extend(mask_to_vgpr(9, VCC));
    w.extend(store(0, 8, 16));
    w.extend(store(0, 9, 20));

    // 6..7: v_subrev_co_ci_u32_sdwa WORD_1 - sext(BYTE_2) -> WORD_1 PRESERVE
    w.extend([
        vop1(1, 10, 0xFF),
        0xCAFE_BEEF,
        vopc(0xC5, 4, 3),
        vop2(0x2A, 10, 0xF9, 2),
        sdwa_ext(1, false, 2, true, 5, false, 5, 2, false),
    ]);
    w.extend(mask_to_vgpr(11, VCC));
    w.extend(store(0, 10, 24));
    w.extend(store(0, 11, 28));
    w.push(S_ENDPGM);

    let module = emit("carry_in_sdwa_clamp", &w, 5);
    for (a, b, cin) in [
        (0xFFFF_FFFFu32, 1u32, false),
        (0x0080_8080, 0x0001_0090, true),
        (0x1234_56FF, 0x0002_0010, false),
        (0x0000_0001, 0x0000_0005, true),
    ] {
        let got = run(&module, &[a, b, u32::from(cin)], 8);
        // 0..1: (BYTE_1(a) + WORD_1(b) + cin) -> BYTE_0 SEXT
        let a0 = (a >> 8) & 0xFF;
        let b0 = b >> 16;
        let (d0, c0) = carry_reference("v_add_co_ci_u32", a0, b0, cin);
        let exp0 = ((d0 as i8) as i32) as u32;
        assert_eq!((got[0], got[1]), (exp0, u32::from(c0)), "case0 {a:#x} {b:#x} {cin}");

        // 2..3: clamp=1 (DWORD+DWORD+cin) -> BYTE_1 PRESERVE into 0xAABB_CCDD, true carry in VCC
        let (d1, c1) = carry_reference("v_add_co_ci_u32", a, b, cin);
        let sat1 = if c1 { u32::MAX } else { d1 };
        let exp1 = (0xAABB_CCDD & !0xFF00) | ((sat1 & 0xFF) << 8);
        assert_eq!((got[2], got[3]), (exp1, u32::from(c1)), "case1 {a:#x} {b:#x} {cin}");

        // 4..5: sub sext(BYTE_0(a)) - WORD_0(b) - cin, clamp=1 -> WORD_0 PAD
        let a2 = ((a as i8) as i32) as u32;
        let b2 = b & 0xFFFF;
        let (d2, c2) = carry_reference("v_sub_co_ci_u32", a2, b2, cin);
        let sat2 = if c2 { 0 } else { d2 };
        assert_eq!((got[4], got[5]), (sat2 & 0xFFFF, u32::from(c2)), "case2 {a:#x} {b:#x} {cin}");

        // 6..7: subrev WORD_1(b) - sext(BYTE_2(a)) - cin -> WORD_1 PRESERVE into 0xCAFE_BEEF
        let a3 = (((a >> 16) as i8) as i32) as u32;
        let b3 = b >> 16;
        let (d3, c3) = carry_reference("v_subrev_co_ci_u32", a3, b3, cin);
        let exp3 = (d3 << 16) | 0xBEEF;
        assert_eq!((got[6], got[7]), (exp3, u32::from(c3)), "case3 {a:#x} {b:#x} {cin}");
    }

    // 2. Negative tests: VOP3B SDWA / invalid modifiers -> "valu modifier"; VOP2 DPP -> "valu dpp".
    let refuse = |words: &[u32]| -> &'static str {
        let p = build(words, false);
        compute_refusal(&p, 0)
    };
    // abs / omod / literal / reserved dst_sel=7 / sext>3 on v_add_co_ci_u32_sdwa
    assert_eq!(
        refuse(&[vop2(0x28, 4, 0xF9, 2), sdwa_ext(1, false, 6, false, 6, false, 6, 0, false) | (1 << 21), S_ENDPGM]),
        "valu modifier"
    );
    assert_eq!(
        refuse(&[vop2(0x28, 4, 0xF9, 2), sdwa_ext(1, false, 6, false, 6, false, 6, 0, false) | (1 << 14), S_ENDPGM]),
        "valu modifier"
    );
    assert_eq!(
        refuse(&[vop2(0x28, 4, 0xF9, 2), sdwa_ext(0xFF, true, 6, false, 6, false, 6, 0, false), S_ENDPGM]),
        "valu modifier"
    );
    assert_eq!(
        refuse(&[vop2(0x28, 4, 0xF9, 2), sdwa_ext(1, false, 6, false, 6, false, 7, 0, false), S_ENDPGM]),
        "valu modifier"
    );
    // VOP2 carry-in DPP -> "valu dpp"
    assert_eq!(
        refuse(&[vop2(0x28, 4, 0xFA, 2), dpp16_ext(0x111, 0xF, 0xF, false, false, 1), S_ENDPGM]),
        "valu dpp"
    );
    // VOP2 carry-in DPP with invalid abs -> "valu modifier"
    assert_eq!(
        refuse(&[
            vop2(0x28, 4, 0xFA, 2),
            dpp16_ext(0x111, 0xF, 0xF, false, false, 1) | (1 << 21),
            S_ENDPGM
        ]),
        "valu modifier"
    );
}
