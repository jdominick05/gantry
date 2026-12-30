//! Additional packed dot products: `v_dot2_f32_f16`, `v_dot2c_f32_f16`,
//! `v_dot2_i32_i16`, `v_dot2_u32_u16`, `v_dot4_u32_u8`, `v_dot8_i32_i4`, and
//! `v_dot8_u32_u4`.
use super::*;

const OUT: u64 = 0x0000_0001_0000_3000;
const V: u32 = 256;
const S_ENDPGM: u32 = 0xBF81_0000;
const OP_UDOT: u32 = 4451;
const OP_UDOT_ACC_SAT: u32 = 4454;

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | op << 9 | src0
}

const fn vop2(op: u32, vdst: u32, vsrc1: u32, src0: u32) -> u32 {
    op << 25 | vdst << 17 | vsrc1 << 9 | src0
}

#[allow(clippy::too_many_arguments)]
const fn vop3p(
    op: u32,
    vdst: u32,
    src: [u32; 3],
    opsel: u32,
    opsel_hi: u32,
    neg: u32,
    neg_hi: u32,
    clamp: u32,
) -> [u32; 2] {
    [
        0xCC00_0000
            | op << 16
            | clamp << 15
            | (opsel_hi >> 2) << 14
            | opsel << 11
            | neg_hi << 8
            | vdst,
        src[0] | src[1] << 9 | src[2] << 18 | (opsel_hi & 3) << 27 | neg << 29,
    ]
}

fn store(data: u32, slot: u32) -> [u32; 3] {
    [vop1(1, 10, 0x80), 0xDC70_8000 | (4 * slot), data << 8 | 10]
}

fn loads() -> Vec<u32> {
    vec![vop1(1, 1, 2), vop1(1, 2, 3), vop1(1, 3, 4)]
}

fn emit_w(name: &str, words: &[u32], wave64: bool) -> SpirvModule {
    let program = build(words, wave64);
    let module = emit_compute(&program, &no_io(), 5, [1, 1, 1])
        .unwrap_or_else(|e| panic!("{name} (wave64={wave64}): {e:?}"));
    let lanes = if wave64 { 64 } else { 32 };
    dump_module(&format!("{name}_wave{lanes}"), &module.words);
    module
}

fn run(module: &SpirvModule, args: [u32; 3], count: u32) -> Vec<u32> {
    let mut push = vec![OUT as u32, (OUT >> 32) as u32];
    push.extend_from_slice(&args);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(&module.words, &push, &mut mem);
    (0..count).map(|i| mem[&(OUT + 4 * u64::from(i))]).collect()
}

fn capabilities(words: &[u32]) -> Vec<u32> {
    instructions(words)
        .into_iter()
        .filter_map(|(op, ops)| (op == 17).then(|| ops[0]))
        .collect()
}

fn count_op(words: &[u32], opcode: u32) -> usize {
    instructions(words)
        .into_iter()
        .filter(|&(op, _)| op == opcode)
        .count()
}

fn f16_to_f32(h: u16) -> f32 {
    let s = u32::from(h & 0x8000) << 16;
    let e = u32::from((h >> 10) & 0x1F);
    let m = u32::from(h & 0x03FF);
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            let sh = m.leading_zeros() - 21;
            s | ((113 - sh) << 23) | ((m << (sh + 13)) & 0x7F_FFFF)
        }
    } else if e == 31 {
        s | 0x7F80_0000 | (m << 13)
    } else {
        s | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

#[test]
fn dot2_f32_f16_and_dot2c_f32_f16_values_modifiers_and_exec() {
    let mut w = loads();
    // Slot 0: plain v_dot2_f32_f16 v4, v1, v2, v3 (VOP3P 0x13).
    w.extend(vop3p(0x13, 4, [V + 1, V + 2, V + 3], 0, 7, 0, 0, 0));
    w.extend(store(4, 0));
    // Slot 1: opsel swap on src0 (lo=1, hi=0), neg on src0.lo & src1.hi & src2, clamp=1.
    w.extend(vop3p(0x13, 5, [V + 1, V + 2, V + 3], 1, 6, 0b101, 0b010, 1));
    w.extend(store(5, 1));
    // Slot 2: v_dot2c_f32_f16 v6, v1, v2 (VOP2 0x02) accumulating into v6=v3.
    w.extend([vop1(1, 6, 4), vop2(0x02, 6, 2, V + 1)]);
    w.extend(store(6, 2));
    w.push(S_ENDPGM);

    // 1.5 = 0x3E00, -2.0 = 0xC000; 0.5 = 0x3800, 4.0 = 0x4400.
    let a = 0xC000_3E00u32; // lo=1.5, hi=-2.0
    let b = 0x4400_3800u32; // lo=0.5, hi=4.0
    let c = 10.0f32.to_bits();
    for wave64 in [false, true] {
        let module = emit_w("dot2_f32_f16", &w, wave64);
        let caps = capabilities(&module.words);
        assert!(
            !caps.contains(&6018) && !caps.contains(&6019),
            "v_dot2_f32_f16 must not declare integer DotProduct capability"
        );
        let got = run(&module, [a, b, c], 3);
        let lo0 = f16_to_f32(a as u16);
        let hi0 = f16_to_f32((a >> 16) as u16);
        let lo1 = f16_to_f32(b as u16);
        let hi1 = f16_to_f32((b >> 16) as u16);
        let acc = f32::from_bits(c);
        // Plain: fma(hi0, hi1, fma(lo0, lo1, acc)) = (-2*4) + (1.5*0.5 + 10) = 2.75.
        let want0 = hi0.mul_add(hi1, lo0.mul_add(lo1, acc));
        // Swapped + negated + clamped:
        // src0_lo = -hi0 = +2.0, src1_lo = lo1 = 0.5 -> +1.0
        // src0_hi = lo0 = 1.5, src1_hi = -hi1 = -4.0 -> -6.0
        // acc = -10.0 -> sum = -15.0 -> clamped to 0.0.
        let want1 = lo0.mul_add(-hi1, (-hi0).mul_add(lo1, -acc)).clamp(0.0, 1.0);
        assert_eq!(got, [want0.to_bits(), want1.to_bits(), want0.to_bits()]);
    }

    // EXEC preservation on v_dot2c_f32_f16 in wave32.
    let wave = [
        vop1(1, 1, 0xFF),
        0x3C00_3C00, // [1.0, 1.0]
        vop1(1, 2, 0xFF),
        0x4000_4000,      // [2.0, 2.0]
        vop1(1, 5, 0xF2), // v5 = 1.0
        0x7D84_0080,      // v_cmp_eq_u32 vcc, 0, v0
        0xBE8C_246A,      // s_and_saveexec_b64 s[12:13], vcc
        vop2(0x02, 5, 2, V + 1),
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0
        0xDC70_8000,
        5 << 8 | 3,
        S_ENDPGM,
    ];
    let program = build(&wave, false);
    let module = emit_compute(&program, &thread_id_io(&program), 2, [2, 1, 1]).expect("emit");
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &module.words,
        &[OUT as u32, (OUT >> 32) as u32],
        2,
        &mut mem,
    );
    assert_eq!(
        (mem[&OUT], mem[&(OUT + 4)]),
        (5.0f32.to_bits(), 1.0f32.to_bits())
    );
}

#[test]
fn dot2_i32_i16_and_dot2_u32_u16_wrap_saturate_and_no_dot_cap() {
    let mut w = loads();
    // 0: v_dot2_i32_i16 wrap, 1: clamp, 2: v_dot2_u32_u16 wrap, 3: clamp, 4: opsel broadcast lo.
    w.extend(vop3p(0x14, 4, [V + 1, V + 2, V + 3], 0, 7, 0, 0, 0));
    w.extend(store(4, 0));
    w.extend(vop3p(0x14, 4, [V + 1, V + 2, V + 3], 0, 7, 0, 0, 1));
    w.extend(store(4, 1));
    w.extend(vop3p(0x15, 4, [V + 1, V + 2, V + 3], 0, 7, 0, 0, 0));
    w.extend(store(4, 2));
    w.extend(vop3p(0x15, 4, [V + 1, V + 2, V + 3], 0, 7, 0, 0, 1));
    w.extend(store(4, 3));
    w.extend(vop3p(0x14, 4, [V + 1, V + 2, V + 3], 0, 4, 0, 0, 0));
    w.extend(store(4, 4));
    w.push(S_ENDPGM);

    let pairs = [
        (0x8000_8000u32, 0x8000_8000u32, 0u32), // (-32768)^2 * 2 = +2^31 overflows i32!
        (0x8000_8000, 0x7FFF_7FFF, 0x8000_0000), // deep negative saturation
        (0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF), // max u16 dot + max u32
        (0x0003_FFFE, 0x0004_0005, 10),         // mixed signs
    ];
    for wave64 in [false, true] {
        let module = emit_w("dot2_int", &w, wave64);
        let caps = capabilities(&module.words);
        assert!(!caps.contains(&6018) && !caps.contains(&6019));
        for (a, b, c) in pairs {
            let got = run(&module, [a, b, c], 5);
            let (as0, as1) = (i64::from(a as i16), i64::from((a >> 16) as i16));
            let (bs0, bs1) = (i64::from(b as i16), i64::from((b >> 16) as i16));
            let ssum = as0 * bs0 + as1 * bs1 + i64::from(c as i32);
            let (au0, au1) = (u64::from(a as u16), u64::from((a >> 16) as u16));
            let (bu0, bu1) = (u64::from(b as u16), u64::from((b >> 16) as u16));
            let usum = au0 * bu0 + au1 * bu1 + u64::from(c);
            let bcast = as0 * bs0 + as0 * bs0 + i64::from(c as i32);
            assert_eq!(
                got,
                [
                    ssum as u32,
                    ssum.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32 as u32,
                    usum as u32,
                    usum.min(u64::from(u32::MAX)) as u32,
                    bcast as u32,
                ],
                "wave64={wave64} a={a:#x} b={b:#x} c={c:#x}"
            );
        }
    }
}

#[test]
fn dot4_u32_u8_uses_op_udot_and_matches_wrap_and_sat() {
    let mut w = loads();
    w.extend(vop3p(0x17, 4, [V + 1, V + 2, V + 3], 0, 7, 0, 0, 0));
    w.extend(store(4, 0));
    w.extend(vop3p(0x17, 4, [V + 1, V + 2, V + 3], 0, 7, 0, 0, 1));
    w.extend(store(4, 1));
    w.push(S_ENDPGM);

    for wave64 in [false, true] {
        let module = emit_w("dot4_u32_u8", &w, wave64);
        assert_eq!(count_op(&module.words, OP_UDOT), 1);
        assert_eq!(count_op(&module.words, OP_UDOT_ACC_SAT), 1);
        let caps = capabilities(&module.words);
        assert!(caps.contains(&6018) && caps.contains(&6019));
        for (a, b, c) in [
            (0xFFFF_FFFFu32, 0xFFFF_FFFFu32, 0xFFFF_FF00u32),
            (0x807F_0100, 0x0203_0405, 0),
            (0xFFFF_FFFF, 0x0101_0101, 0xFFFF_FC03),
        ] {
            let dot: u32 = a
                .to_le_bytes()
                .iter()
                .zip(b.to_le_bytes())
                .map(|(&x, y)| u32::from(x) * u32::from(y))
                .sum();
            let got = run(&module, [a, b, c], 2);
            assert_eq!(got, [dot.wrapping_add(c), dot.saturating_add(c)]);
        }
    }
}

#[test]
fn dot8_i32_i4_and_dot8_u32_u4_decode_wrap_saturate_and_refuse_bad_mods() {
    let mut w = loads();
    // VOP3P 0x18 (`v_dot8_i32_i4`) and 0x19 (`v_dot8_u32_u4`), wrap & clamp.
    w.extend(vop3p(0x18, 4, [V + 1, V + 2, V + 3], 0, 7, 0, 0, 0));
    w.extend(store(4, 0));
    w.extend(vop3p(0x18, 4, [V + 1, V + 2, V + 3], 0, 7, 0, 0, 1));
    w.extend(store(4, 1));
    w.extend(vop3p(0x19, 4, [V + 1, V + 2, V + 3], 0, 7, 0, 0, 0));
    w.extend(store(4, 2));
    w.extend(vop3p(0x19, 4, [V + 1, V + 2, V + 3], 0, 7, 0, 0, 1));
    w.extend(store(4, 3));
    w.push(S_ENDPGM);

    let program = build(&w, false);
    assert!(
        program
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| i.name() == "v_dot8_i32_i4")
    );

    let sext4 = |n: u32| -> i64 { ((n as i32) << 28 >> 28) as i64 };
    for wave64 in [false, true] {
        let module = emit_w("dot8_int", &w, wave64);
        let caps = capabilities(&module.words);
        assert!(!caps.contains(&6018) && !caps.contains(&6019));
        for (a, b, c) in [
            (0x8888_8888, 0x8888_8888, 0x7FFF_FF00), // (-8)*(-8)*8 = +512 -> i32 sat
            (0x8888_8888, 0x7777_7777, 0x8000_0050), // (-8)*7*8 = -448 -> i32 min sat
            (0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FF00), // 15*15*8 = 1800 -> u32 sat
            (0x1234_5678, 0x9ABC_DEF0, 7),
        ] {
            let sdot: i64 = (0..8)
                .map(|k| sext4(a >> (4 * k) & 0xF) * sext4(b >> (4 * k) & 0xF))
                .sum();
            let udot: u64 = (0..8)
                .map(|k| u64::from(a >> (4 * k) & 0xF) * u64::from(b >> (4 * k) & 0xF))
                .sum();
            let ssum = sdot + i64::from(c as i32);
            let usum = udot + u64::from(c);
            let got = run(&module, [a, b, c], 4);
            assert_eq!(
                got,
                [
                    ssum as u32,
                    ssum.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32 as u32,
                    usum as u32,
                    usum.min(u64::from(u32::MAX)) as u32,
                ]
            );
        }
    }

    // Refusals by name on new dot variants.
    let refuse = |inst: &[u32]| {
        let mut r = loads();
        r.extend_from_slice(inst);
        r.extend(store(4, 0));
        r.push(S_ENDPGM);
        compute_refusal(&build(&r, false), 5)
    };
    assert_eq!(
        refuse(&vop3p(0x13, 4, [V + 1, V + 2, V + 3], 0, 7, 0, 0b100, 0)),
        "dot product source modifier"
    );
    assert_eq!(
        refuse(&vop3p(0x18, 4, [V + 1, V + 2, V + 3], 0b100, 7, 0, 0, 0)),
        "dot product operand select on src2"
    );
    assert_eq!(
        refuse(&[vop2(0x02, 4, 2, 0xF9), 0x0606_0601]),
        "dot product with SDWA"
    );
    assert_eq!(
        refuse(&[vop2(0x02, 4, 2, 0xFA), 0xFF00_E401]),
        "dot product with DPP"
    );
}
