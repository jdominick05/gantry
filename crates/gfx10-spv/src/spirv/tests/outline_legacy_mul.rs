//! Tests and size measurements for outlining `legacy_mul` and `flush_denormal`.

use super::root::{global_store, root_interp, v_mov_const, v_mov_sgpr};
use super::*;

const OP_F_MUL: u32 = 133;
const OP_F_ADD: u32 = 129;

const fn v_mul_legacy_f32(vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (0x07 << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn v_mad_legacy_f32(vdst: u32, src0: u32, src1: u32, src2: u32) -> [u32; 2] {
    [
        0xD540_0000 | vdst,
        (src0 & 0x1FF) | ((src1 & 0x1FF) << 9) | ((src2 & 0x1FF) << 18),
    ]
}

const fn v_rcp_f32(vdst: u32, src0: u32) -> u32 {
    0x7E00_5400 | (vdst << 17) | (src0 & 0x1FF)
}

fn assert_legacy_bits_eq(got: u32, expected: u32, ctx: &str) {
    if f32::from_bits(expected).is_nan() {
        // IEEE 754 / SPIR-V OpFMul and OpFAdd do not constrain NaN payload or
        // sign across host OS LLVM lowering (e.g. qNaN * sNaN on Linux x86_64
        // vs Windows). All non-NaN results remain exact bit-for-bit.
        assert!(
            f32::from_bits(got).is_nan(),
            "{ctx}: got {got:#010x} (non-NaN), expected NaN ({expected:#010x})"
        );
    } else {
        assert_eq!(
            got, expected,
            "{ctx}: got {got:#010x}, expected {expected:#010x}"
        );
    }
}

fn ref_flush_denormal(bits: u32) -> u32 {
    let x = f32::from_bits(bits);
    if x.abs() < f32::from_bits(MIN_NORMAL) {
        bits & SIGN_BIT
    } else {
        bits
    }
}

fn ref_legacy_mul(a: u32, b: u32) -> u32 {
    let la = ref_flush_denormal(a);
    let rb = ref_flush_denormal(b);
    let prod = (f32::from_bits(la) * f32::from_bits(rb)).to_bits();
    let fl = ref_flush_denormal(prod);
    if (la & ABS_MASK) == 0 || (rb & ABS_MASK) == 0 {
        0
    } else {
        fl
    }
}

fn ref_legacy_fma(a: u32, b: u32, c: u32) -> u32 {
    let la = ref_flush_denormal(a);
    let rb = ref_flush_denormal(b);
    let addend = ref_flush_denormal(c);
    let sum = if (la & ABS_MASK) == 0 || (rb & ABS_MASK) == 0 {
        (0.0f32 + f32::from_bits(addend)).to_bits()
    } else {
        f32::from_bits(la)
            .mul_add(f32::from_bits(rb), f32::from_bits(addend))
            .to_bits()
    };
    ref_flush_denormal(sum)
}

const EDGE_VALUES: &[(u32, &str)] = &[
    (0x0000_0000, "+0.0"),
    (0x8000_0000, "-0.0"),
    (0x0000_0001, "+denorm_min"),
    (0x007F_FFFF, "+denorm_max"),
    (0x8000_0001, "-denorm_min"),
    (0x807F_FFFF, "-denorm_max"),
    (0x3F80_0000, "+1.0"),
    (0xBF80_0000, "-1.0"),
    (0x4020_0000, "+2.5"),
    (0xC060_0000, "-3.5"),
    (0x7F80_0000, "+Inf"),
    (0xFF80_0000, "-Inf"),
    (0x7FC0_0000, "qNaN"),
    (0x7F80_0001, "sNaN"),
    (0xFFC0_0000, "-qNaN"),
];

/// The software flush, and the device's where it offers one.
fn denorm_modes() -> [(&'static str, EmitOptions); 2] {
    [
        ("software", EmitOptions::default()),
        ("hw_ftz", hw_ftz_opts()),
    ]
}

fn legacy_mul_32_module() -> SpirvModule {
    let mut cw = Vec::new();
    cw.push(v_mov_sgpr(1, 2)); // v1 = s2
    cw.push(v_mov_sgpr(2, 3)); // v2 = s3
    for i in 0..32u32 {
        let dst = 4 + (i % 8);
        let lhs = if i == 0 {
            256 + 1
        } else {
            256 + (4 + ((i - 1) % 8))
        };
        let rhs = if i % 2 == 0 { 2 } else { 1 };
        cw.push(v_mul_legacy_f32(dst, lhs, rhs));
    }
    cw.push(v_mov_const(0, 0x80)); // v0 = 0
    cw.extend(global_store(0, 4 + 7, 0, 0));
    cw.push(0xBF81_0000);
    let program = build(&cw, false);
    assert_eq!(
        program
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|inst| inst.name() == "v_mul_legacy_f32")
            .count(),
        32
    );
    emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit 32x v_mul_legacy_f32")
}

#[test]
fn legacy_mul_edge_cases_bit_exact_via_root_interp() {
    const OUT: u64 = 0x1000_0000;
    let cw = [
        v_mov_sgpr(1, 2),            // v1 = s2
        v_mov_sgpr(2, 3),            // v2 = s3
        v_mul_legacy_f32(3, 257, 2), // v3 = legacy_mul(v1, v2)
        v_mov_const(0, 0x80),        // v0 = 0
        global_store(0, 3, 0, 0)[0],
        global_store(0, 3, 0, 0)[1],
        0xBF81_0000,
    ];
    let program = build(&cw, false);
    assert_eq!(program.blocks[0].insts[2].name(), "v_mul_legacy_f32");
    for (mode, options) in denorm_modes() {
        let module = emit_compute_with_options(&program, &no_io(), 4, [1, 1, 1], 0, options)
            .expect("emit v_mul_legacy_f32");
        validate_vulkan_spirv(&format!("legacy_mul_edge_{mode}"), &module.words);

        for &(a, a_name) in EDGE_VALUES {
            for &(b, b_name) in EDGE_VALUES {
                let mut env = root_interp::Env {
                    push: vec![OUT as u32, (OUT >> 32) as u32, a, b],
                    ..Default::default()
                };
                root_interp::run(&module.words, &mut env);
                assert_legacy_bits_eq(
                    env.memory[&OUT],
                    ref_legacy_mul(a, b),
                    &format!("{mode} v_mul_legacy_f32({a_name}={a:#010x}, {b_name}={b:#010x})"),
                );
            }
        }
    }
}

/// A constant or repeated operand, which hardware FTZ writes with less.
#[test]
fn legacy_mul_edge_cases_with_known_operands_via_root_interp() {
    const OUT: u64 = 0x1000_0000;
    // The operand field of src0, its literal, and the value it reads (`None`: `v1` again).
    let forms: [(u32, Option<u32>, Option<u32>); 5] = [
        (128, None, Some(0)),
        (244, None, Some(0x4000_0000)),
        (255, Some(0xBF00_0000), Some(0xBF00_0000)),
        (255, Some(0x7F80_0000), Some(0x7F80_0000)),
        (257, None, None),
    ];
    for (src0, literal, constant) in forms {
        let mut cw = vec![v_mov_sgpr(1, 2), v_mul_legacy_f32(3, src0, 1)];
        cw.extend(literal);
        cw.push(v_mov_const(0, 0x80));
        cw.extend(global_store(0, 3, 0, 0));
        cw.push(0xBF81_0000);
        let program = build(&cw, false);
        for (mode, options) in denorm_modes() {
            let module = emit_compute_with_options(&program, &no_io(), 3, [1, 1, 1], 0, options)
                .expect("emit v_mul_legacy_f32");
            validate_vulkan_spirv(&format!("legacy_mul_known_{mode}_{src0}"), &module.words);
            for &(b, b_name) in EDGE_VALUES {
                let mut env = root_interp::Env {
                    push: vec![OUT as u32, (OUT >> 32) as u32, b],
                    ..Default::default()
                };
                root_interp::run(&module.words, &mut env);
                assert_legacy_bits_eq(
                    env.memory[&OUT],
                    ref_legacy_mul(constant.unwrap_or(b), b),
                    &format!("{mode} src0 {src0} {literal:?} x {b_name}={b:#010x}"),
                );
            }
        }
    }
}

#[test]
fn legacy_mad_edge_cases_bit_exact_via_root_interp() {
    const OUT: u64 = 0x1000_0000;
    let [mad0, mad1] = v_mad_legacy_f32(4, 257, 258, 259);
    let cw = [
        v_mov_sgpr(1, 2),     // v1 = s2
        v_mov_sgpr(2, 3),     // v2 = s3
        v_mov_sgpr(3, 4),     // v3 = s4
        mad0,                 // v_mad_legacy_f32 v4, v1, v2, v3
        mad1,                 //
        v_mov_const(0, 0x80), // v0 = 0
        global_store(0, 4, 0, 0)[0],
        global_store(0, 4, 0, 0)[1],
        0xBF81_0000,
    ];
    let program = build(&cw, false);
    assert_eq!(program.blocks[0].insts[3].name(), "v_fma_legacy_f32");

    let cases: &[(u32, u32, u32, &str)] = &[
        (0x0000_0000, 0x7F80_0000, 0x0000_0000, "+0 * +Inf + +0"),
        (0x8000_0000, 0x7F80_0000, 0x8000_0000, "-0 * +Inf + -0"),
        (0x0000_0000, 0xFF80_0000, 0x8000_0000, "+0 * -Inf + -0"),
        (0x8000_0000, 0xFF80_0000, 0x0000_0000, "-0 * -Inf + +0"),
        (0x0000_0000, 0x7FC0_0000, 0x8000_0000, "+0 * qNaN + -0"),
        (0x8000_0000, 0x7F80_0001, 0x3F80_0000, "-0 * sNaN + 1.0"),
        (0x0000_0000, 0xFFC0_0000, 0xC060_0000, "+0 * -qNaN + -3.5"),
        (0x0000_0001, 0x7F80_0000, 0x0000_0000, "+denorm * +Inf + +0"),
        (
            0x807F_FFFF,
            0xFF80_0000,
            0x8000_0001,
            "-denorm * -Inf + -denorm",
        ),
        (
            0x0080_0000,
            0x3F00_0000,
            0x0000_0000,
            "min_normal * 0.5 + +0",
        ),
        (
            0x8080_0000,
            0x3F00_0000,
            0x8000_0000,
            "-min_normal * 0.5 + -0",
        ),
        (
            0x3F80_0001,
            0x3F7F_FFFF,
            0xBF80_0000,
            "fused (1+2^-23)*(1-2^-23)-1",
        ),
        (0x7F80_0000, 0x7F80_0000, 0xFF80_0000, "+Inf * +Inf + -Inf"),
        (0x7FC0_0000, 0x4020_0000, 0x3F80_0000, "qNaN * 2.5 + 1.0"),
        (
            0x4020_0000,
            0xC060_0000,
            0x007F_FFFF,
            "2.5 * -3.5 + +denorm",
        ),
        (0x3F80_0001, 0x0080_0000, 0x8080_0000, "denorm sum pos"),
        (0xBF80_0001, 0x0080_0000, 0x0080_0000, "denorm sum neg"),
    ];
    for (mode, options) in denorm_modes() {
        let module = emit_compute_with_options(&program, &no_io(), 5, [1, 1, 1], 0, options)
            .expect("emit v_fma_legacy_f32");
        validate_vulkan_spirv(&format!("legacy_mad_edge_{mode}"), &module.words);
        let nc = no_contraction_ids(&instructions(&module.words));
        assert_eq!(nc.len(), 0, "fused GLSL Fma needs no NoContraction");

        for &(a, b, c, label) in cases {
            let mut env = root_interp::Env {
                push: vec![OUT as u32, (OUT >> 32) as u32, a, b, c],
                ..Default::default()
            };
            root_interp::run(&module.words, &mut env);
            assert_legacy_bits_eq(
                env.memory[&OUT],
                ref_legacy_fma(a, b, c),
                &format!("{mode} v_fma_legacy_f32 [{label}]"),
            );
        }
    }
}

#[test]
fn legacy_mul_32_outlines_to_shared_helpers() {
    let module = legacy_mul_32_module();
    let insts = instructions(&module.words);
    validate_vulkan_spirv("legacy_mul_32", &module.words);
    assert_eq!(
        assert_function_controls("legacy_mul_32", &module.words),
        (1, 2)
    );
    let fn_count = insts.iter().filter(|(op, _)| *op == OP_FUNCTION).count();
    let call_count = insts
        .iter()
        .filter(|(op, _)| *op == OP_FUNCTION_CALL)
        .count();
    let nc = no_contraction_ids(&insts);
    eprintln!(
        "legacy_mul_32: words={} fn_count={fn_count} call_count={call_count} no_contraction={}",
        module.words.len(),
        nc.len()
    );
    assert_eq!(fn_count, 3, "main + flush_denormal + legacy_mul");
    assert_eq!(
        call_count, 35,
        "32 legacy_mul calls + 3 flush_denormal calls inside legacy_mul"
    );
    assert_eq!(nc.len(), 1, "single NoContraction on legacy_mul OpFMul");
    assert!(
        defined_by(&insts, OP_F_MUL, nc[0]).is_some(),
        "NoContraction must decorate legacy_mul's OpFMul"
    );
    assert!(
        module.words.len() < 1000,
        "expected compact outlined output (< 1000 words; baseline inline was 5084 words), got {}",
        module.words.len()
    );
}

#[test]
fn rcp_only_outlines_only_flush_denormal() {
    let cw = [
        v_mov_sgpr(1, 2),
        v_rcp_f32(2, 257),
        v_mov_const(0, 0x80),
        global_store(0, 2, 0, 0)[0],
        global_store(0, 2, 0, 0)[1],
        0xBF81_0000,
    ];
    let program = build(&cw, false);
    assert_eq!(program.blocks[0].insts[1].name(), "v_rcp_f32");
    let module = emit_compute(&program, &no_io(), 3, [1, 1, 1]).expect("emit v_rcp_f32");
    validate_vulkan_spirv("rcp_only", &module.words);
    assert_eq!(assert_function_controls("rcp_only", &module.words), (1, 1));
    let insts = instructions(&module.words);
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_FUNCTION).count(),
        2,
        "main + flush_denormal only (no legacy_mul)"
    );
    assert_eq!(
        insts
            .iter()
            .filter(|(op, _)| *op == OP_FUNCTION_CALL)
            .count(),
        2,
        "2 flush_denormal calls (operand + quotient)"
    );
    assert_eq!(no_contraction_ids(&insts).len(), 0);
}

#[test]
fn plain_mul_emits_no_legacy_helpers() {
    let cw = [
        v_mov_sgpr(1, 2),
        v_mov_sgpr(2, 3),
        0x1006_0501, // v_mul_f32 v3, v1, v2
        v_mov_const(0, 0x80),
        global_store(0, 3, 0, 0)[0],
        global_store(0, 3, 0, 0)[1],
        0xBF81_0000,
    ];
    let program = build(&cw, false);
    assert_eq!(program.blocks[0].insts[2].name(), "v_mul_f32");
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit v_mul_f32");
    validate_vulkan_spirv("plain_mul", &module.words);
    assert_eq!(assert_function_controls("plain_mul", &module.words), (1, 0));
    let insts = instructions(&module.words);
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_FUNCTION).count(),
        1,
        "only main — zero legacy_mul or flush_denormal helpers"
    );
    assert_eq!(
        insts
            .iter()
            .filter(|(op, _)| *op == OP_FUNCTION_CALL)
            .count(),
        0
    );
    assert_eq!(no_contraction_ids(&insts).len(), 0);
}

const OP_CAPABILITY: u32 = 17;
const OP_EXECUTION_MODE: u32 = 16;
const OP_U_LESS_THAN: u32 = 176;
const OP_F_ORD_EQUAL: u32 = 180;
const OP_I_EQUAL: u32 = 170;
const OP_CONSTANT: u32 = 43;
const CAP_DENORM_FTZ: u32 = 4465;
const EXEC_MODE_DENORM_FTZ: u32 = 4460;

fn has_denorm_ftz32(insts: &[(u32, &[u32])]) -> (bool, bool) {
    let has_cap = insts
        .iter()
        .any(|(op, ops)| *op == OP_CAPABILITY && ops == &[CAP_DENORM_FTZ]);
    let has_mode = insts.iter().any(|(op, ops)| {
        *op == OP_EXECUTION_MODE && ops.len() == 3 && ops[1] == EXEC_MODE_DENORM_FTZ && ops[2] == 32
    });
    (has_cap, has_mode)
}

fn hw_ftz_opts() -> EmitOptions {
    EmitOptions::default().with_f32_denorm_mode(F32DenormMode::HardwareFtz32)
}

#[test]
fn legacy_mul_32_hw_ftz_elides_flush_and_compares_with_zero() {
    let mut cw = Vec::new();
    cw.push(v_mov_sgpr(1, 2)); // v1 = s2
    cw.push(v_mov_sgpr(2, 3)); // v2 = s3
    for i in 0..32u32 {
        let dst = 4 + (i % 8);
        let lhs = if i == 0 {
            256 + 1
        } else {
            256 + (4 + ((i - 1) % 8))
        };
        let rhs = if i % 2 == 0 { 2 } else { 1 };
        cw.push(v_mul_legacy_f32(dst, lhs, rhs));
    }
    cw.push(v_mov_const(0, 0x80)); // v0 = 0
    cw.extend(global_store(0, 4 + 7, 0, 0));
    cw.push(0xBF81_0000);
    let program = build(&cw, false);

    let default_mod = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit default");
    let sw_mod =
        emit_compute_with_options(&program, &no_io(), 4, [1, 1, 1], 0, EmitOptions::default())
            .expect("emit sw");
    assert_eq!(
        default_mod.words, sw_mod.words,
        "default must match Software byte-for-byte"
    );

    let hw_mod = emit_compute_with_options(&program, &no_io(), 4, [1, 1, 1], 0, hw_ftz_opts())
        .expect("emit hw_ftz32");
    validate_vulkan_spirv("legacy_mul_32_hw_ftz", &hw_mod.words);
    assert_eq!(
        assert_function_controls("legacy_mul_32_hw_ftz", &hw_mod.words),
        (1, 1)
    );

    let sw_insts = instructions(&sw_mod.words);
    let hw_insts = instructions(&hw_mod.words);
    assert_eq!(has_denorm_ftz32(&sw_insts), (false, false));
    assert_eq!(has_denorm_ftz32(&hw_insts), (true, true));
    assert_eq!(
        hw_insts.iter().filter(|(op, _)| *op == OP_FUNCTION).count(),
        2,
        "main + legacy_mul only"
    );
    assert_eq!(
        hw_insts
            .iter()
            .filter(|(op, _)| *op == OP_FUNCTION_CALL)
            .count(),
        32,
        "32 legacy_mul calls only (0 flush_denormal)"
    );
    let nc = no_contraction_ids(&hw_insts);
    assert_eq!(nc.len(), 1);
    assert!(defined_by(&hw_insts, OP_F_MUL, nc[0]).is_some());

    // The zero test is two float compares, which the flush mode makes true for a
    // denormal, and no integer compare.
    assert_eq!(
        hw_insts
            .iter()
            .filter(|(op, _)| *op == OP_F_ORD_EQUAL)
            .count(),
        2
    );
    assert!(
        !hw_insts
            .iter()
            .any(|(op, _)| *op == OP_I_EQUAL || *op == OP_U_LESS_THAN),
        "HardwareFtz32 legacy_mul must not test operand bits"
    );
    assert!(
        hw_mod.words.len() < sw_mod.words.len(),
        "expected hw_ftz ({}) < sw ({})",
        hw_mod.words.len(),
        sw_mod.words.len()
    );
    eprintln!(
        "legacy_mul_32: sw_words={} hw_ftz_words={} delta={}",
        sw_mod.words.len(),
        hw_mod.words.len(),
        sw_mod.words.len() as isize - hw_mod.words.len() as isize
    );
}

#[test]
fn legacy_mul_hw_ftz_denorm_times_special_returns_pos_zero_via_root_interp() {
    const OUT: u64 = 0x1000_0000;
    let cw = [
        v_mov_sgpr(1, 2),
        v_mov_sgpr(2, 3),
        v_mul_legacy_f32(3, 257, 2),
        v_mov_const(0, 0x80),
        global_store(0, 3, 0, 0)[0],
        global_store(0, 3, 0, 0)[1],
        0xBF81_0000,
    ];
    let program = build(&cw, false);
    let module = emit_compute_with_options(&program, &no_io(), 4, [1, 1, 1], 0, hw_ftz_opts())
        .expect("emit v_mul_legacy_f32 hw_ftz32");
    validate_vulkan_spirv("legacy_mul_hw_ftz_edge", &module.words);

    // Every (±0, ±denorm) operand paired with every edge value (including ±inf and NaN)
    // must return exact +0.0 where the flush mode reaches the zero compare.
    let zero_or_denorm: &[u32] = &[
        0x0000_0000,
        0x8000_0000,
        0x0000_0001,
        0x007F_FFFF,
        0x8000_0001,
        0x807F_FFFF,
    ];
    for &a in zero_or_denorm {
        for &(b, b_name) in EDGE_VALUES {
            let mut env = root_interp::Env {
                push: vec![OUT as u32, (OUT >> 32) as u32, a, b],
                ..Default::default()
            };
            root_interp::run(&module.words, &mut env);
            assert_eq!(
                env.memory[&OUT], 0,
                "hw_ftz legacy_mul({a:#010x}, {b_name}={b:#010x}) must be +0.0"
            );

            let mut env_rev = root_interp::Env {
                push: vec![OUT as u32, (OUT >> 32) as u32, b, a],
                ..Default::default()
            };
            root_interp::run(&module.words, &mut env_rev);
            assert_eq!(
                env_rev.memory[&OUT], 0,
                "hw_ftz legacy_mul({b_name}={b:#010x}, {a:#010x}) must be +0.0"
            );
        }
    }
}

#[test]
fn legacy_mad_rcp_and_mad_f32_hw_ftz_stats_and_validation() {
    // 1. v_mad_legacy_f32
    let [mad0, mad1] = v_mad_legacy_f32(4, 257, 258, 259);
    let mad_legacy_prog = build(
        &[
            v_mov_sgpr(1, 2),
            v_mov_sgpr(2, 3),
            v_mov_sgpr(3, 4),
            mad0,
            mad1,
            v_mov_const(0, 0x80),
            global_store(0, 4, 0, 0)[0],
            global_store(0, 4, 0, 0)[1],
            0xBF81_0000,
        ],
        false,
    );
    let sw = emit_compute_with_options(
        &mad_legacy_prog,
        &no_io(),
        5,
        [1, 1, 1],
        0,
        EmitOptions::default(),
    )
    .unwrap();
    let hw = emit_compute_with_options(&mad_legacy_prog, &no_io(), 5, [1, 1, 1], 0, hw_ftz_opts())
        .unwrap();
    validate_vulkan_spirv("mad_legacy_hw_ftz", &hw.words);
    let hw_insts = instructions(&hw.words);
    assert_eq!(has_denorm_ftz32(&hw_insts), (true, true));
    assert_eq!(
        hw_insts.iter().filter(|(op, _)| *op == OP_FUNCTION).count(),
        1
    );
    assert_eq!(
        hw_insts
            .iter()
            .filter(|(op, _)| *op == OP_FUNCTION_CALL)
            .count(),
        0
    );
    assert_eq!(no_contraction_ids(&hw_insts).len(), 0);
    assert!(hw.words.len() < sw.words.len());
    eprintln!(
        "mad_legacy: sw_words={} hw_ftz_words={} delta={}",
        sw.words.len(),
        hw.words.len(),
        sw.words.len() as isize - hw.words.len() as isize
    );

    // 2. v_rcp_f32
    let rcp_prog = build(
        &[
            v_mov_sgpr(1, 2),
            v_rcp_f32(2, 257),
            v_mov_const(0, 0x80),
            global_store(0, 2, 0, 0)[0],
            global_store(0, 2, 0, 0)[1],
            0xBF81_0000,
        ],
        false,
    );
    let sw =
        emit_compute_with_options(&rcp_prog, &no_io(), 3, [1, 1, 1], 0, EmitOptions::default())
            .unwrap();
    let hw =
        emit_compute_with_options(&rcp_prog, &no_io(), 3, [1, 1, 1], 0, hw_ftz_opts()).unwrap();
    validate_vulkan_spirv("rcp_hw_ftz", &hw.words);
    let hw_insts = instructions(&hw.words);
    assert_eq!(has_denorm_ftz32(&hw_insts), (true, true));
    assert_eq!(
        hw_insts.iter().filter(|(op, _)| *op == OP_FUNCTION).count(),
        1
    );
    assert_eq!(
        hw_insts
            .iter()
            .filter(|(op, _)| *op == OP_FUNCTION_CALL)
            .count(),
        0
    );
    assert!(hw.words.len() < sw.words.len());
    eprintln!(
        "rcp_only: sw_words={} hw_ftz_words={} delta={}",
        sw.words.len(),
        hw.words.len(),
        sw.words.len() as isize - hw.words.len() as isize
    );

    // 3. v_mad_f32
    let mad_prog = build(
        &[
            v_mov_sgpr(1, 2),
            v_mov_sgpr(2, 3),
            v_mov_sgpr(3, 4),
            0xD541_0004, // v_mad_f32 v4, v1, v2, v3
            0x040E_0501,
            v_mov_const(0, 0x80),
            global_store(0, 4, 0, 0)[0],
            global_store(0, 4, 0, 0)[1],
            0xBF81_0000,
        ],
        false,
    );
    let sw =
        emit_compute_with_options(&mad_prog, &no_io(), 5, [1, 1, 1], 0, EmitOptions::default())
            .unwrap();
    let hw =
        emit_compute_with_options(&mad_prog, &no_io(), 5, [1, 1, 1], 0, hw_ftz_opts()).unwrap();
    validate_vulkan_spirv("mad_f32_hw_ftz", &hw.words);
    let hw_insts = instructions(&hw.words);
    assert_eq!(has_denorm_ftz32(&hw_insts), (true, true));
    assert_eq!(
        hw_insts.iter().filter(|(op, _)| *op == OP_FUNCTION).count(),
        1
    );
    assert_eq!(
        hw_insts
            .iter()
            .filter(|(op, _)| *op == OP_FUNCTION_CALL)
            .count(),
        0
    );
    assert_eq!(no_contraction_ids(&hw_insts).len(), 2);
    assert!(hw.words.len() < sw.words.len());
    eprintln!(
        "mad_f32: sw_words={} hw_ftz_words={} delta={}",
        sw.words.len(),
        hw.words.len(),
        sw.words.len() as isize - hw.words.len() as isize
    );
}

#[test]
fn plain_mul_hw_ftz_does_not_emit_capability_and_matches_default() {
    let cw = [
        v_mov_sgpr(1, 2),
        v_mov_sgpr(2, 3),
        0x1006_0501, // v_mul_f32 v3, v1, v2
        v_mov_const(0, 0x80),
        global_store(0, 3, 0, 0)[0],
        global_store(0, 3, 0, 0)[1],
        0xBF81_0000,
    ];
    let program = build(&cw, false);
    let sw = emit_compute_with_options(&program, &no_io(), 4, [1, 1, 1], 0, EmitOptions::default())
        .unwrap();
    let hw = emit_compute_with_options(&program, &no_io(), 4, [1, 1, 1], 0, hw_ftz_opts()).unwrap();
    assert_eq!(sw.words, hw.words);
    assert_eq!(has_denorm_ftz32(&instructions(&hw.words)), (false, false));
}

#[test]
fn hw_ftz_falls_back_to_software_for_denormal_sensitive_ops_end_to_end() {
    // v_ldexp_f32 (omod == 0) alongside v_mul_legacy_f32 now emits HardwareFtz32.
    let ldexp_prog = build(
        &[
            v_mov_sgpr(1, 2),
            v_mov_sgpr(2, 3),
            v_mul_legacy_f32(3, 257, 2),
            0xD762_0004, // v_ldexp_f32 v4, v3, s2 (omod=0)
            0x0000_0503,
            v_mov_const(0, 0x80),
            global_store(0, 4, 0, 0)[0],
            global_store(0, 4, 0, 0)[1],
            0xBF81_0000,
        ],
        false,
    );
    assert!(
        ldexp_prog.blocks[0]
            .insts
            .iter()
            .any(|i| i.name() == "v_ldexp_f32"),
        "expected v_ldexp_f32"
    );
    let sw = emit_compute_with_options(
        &ldexp_prog,
        &no_io(),
        4,
        [1, 1, 1],
        0,
        EmitOptions::default(),
    )
    .unwrap();
    let hw =
        emit_compute_with_options(&ldexp_prog, &no_io(), 4, [1, 1, 1], 0, hw_ftz_opts()).unwrap();
    validate_vulkan_spirv("ldexp_omod0_hw_ftz", &hw.words);
    assert_eq!(
        has_denorm_ftz32(&instructions(&hw.words)),
        (true, true),
        "v_ldexp_f32 with omod == 0 must emit HardwareFtz32"
    );
    assert!(hw.words.len() < sw.words.len());

    // v_ldexp_f32 with omod != 0 alongside v_mul_legacy_f32 must fall back to Software
    // because apply_valu_post emits OpFMul by 2.0/4.0/0.5.
    let ldexp_omod_prog = build(
        &[
            v_mov_sgpr(1, 2),
            v_mov_sgpr(2, 3),
            v_mul_legacy_f32(3, 257, 2),
            0xD762_0004, // v_ldexp_f32 v4, v3, s2 div:2 (omod=3)
            0x1800_0503,
            v_mov_const(0, 0x80),
            global_store(0, 4, 0, 0)[0],
            global_store(0, 4, 0, 0)[1],
            0xBF81_0000,
        ],
        false,
    );
    assert!(
        ldexp_omod_prog.blocks[0]
            .insts
            .iter()
            .any(|i| i.name() == "v_ldexp_f32"),
        "expected v_ldexp_f32"
    );
    let sw_o = emit_compute_with_options(
        &ldexp_omod_prog,
        &no_io(),
        4,
        [1, 1, 1],
        0,
        EmitOptions::default(),
    )
    .unwrap();
    let hw_o =
        emit_compute_with_options(&ldexp_omod_prog, &no_io(), 4, [1, 1, 1], 0, hw_ftz_opts())
            .unwrap();
    assert_eq!(has_denorm_ftz32(&instructions(&hw_o.words)), (false, false));
    assert_eq!(
        sw_o.words, hw_o.words,
        "v_ldexp_f32 omod != 0 fallback must emit identical Software module"
    );

    // v_frexp_mant_f32 and v_frexp_exp_i32_f32 alongside v_mul_legacy_f32 emit HardwareFtz32.
    let frexp_prog = build(
        &[
            v_mov_sgpr(1, 2),
            v_mov_sgpr(2, 3),
            v_mul_legacy_f32(3, 257, 2),
            0x7E08_8103, // v_frexp_mant_f32 v4, v3
            0x7E0A_7F03, // v_frexp_exp_i32_f32 v5, v3
            v_mov_const(0, 0x80),
            global_store(0, 4, 0, 0)[0],
            global_store(0, 4, 0, 0)[1],
            v_mov_const(0, 0x84),
            global_store(0, 5, 0, 0)[0],
            global_store(0, 5, 0, 0)[1],
            0xBF81_0000,
        ],
        false,
    );
    let sw_f = emit_compute_with_options(
        &frexp_prog,
        &no_io(),
        4,
        [1, 1, 1],
        0,
        EmitOptions::default(),
    )
    .unwrap();
    let hw_f =
        emit_compute_with_options(&frexp_prog, &no_io(), 4, [1, 1, 1], 0, hw_ftz_opts()).unwrap();
    validate_vulkan_spirv("frexp_hw_ftz", &hw_f.words);
    assert_eq!(
        has_denorm_ftz32(&instructions(&hw_f.words)),
        (true, true),
        "v_frexp_*_f32 must emit HardwareFtz32"
    );
    assert!(hw_f.words.len() < sw_f.words.len());

    // v_cmp_class_f32 alongside v_mul_legacy_f32 must fall back to Software.
    let class_prog = build(
        &[
            v_mov_sgpr(1, 2),
            v_mul_legacy_f32(2, 257, 1),
            0x7D10_0501, // v_cmp_class_f32 vcc, v1, v2
            v_mov_const(0, 0x80),
            global_store(0, 2, 0, 0)[0],
            global_store(0, 2, 0, 0)[1],
            0xBF81_0000,
        ],
        false,
    );
    assert!(
        class_prog.blocks[0]
            .insts
            .iter()
            .any(|i| i.name() == "v_cmp_class_f32"),
        "expected v_cmp_class_f32"
    );
    let sw_c = emit_compute_with_options(
        &class_prog,
        &no_io(),
        3,
        [1, 1, 1],
        0,
        EmitOptions::default(),
    )
    .unwrap();
    let hw_c =
        emit_compute_with_options(&class_prog, &no_io(), 3, [1, 1, 1], 0, hw_ftz_opts()).unwrap();
    assert_eq!(has_denorm_ftz32(&instructions(&hw_c.words)), (false, false));
    assert_eq!(sw_c.words, hw_c.words);
}

const CLASS_OUT: u64 = 0x1_0000_0000;

/// `out = v_cmp_class_f32(a * b, mask) ? 1 : 0` with `a` and `b` pushed, so the input of the
/// compare comes from a float operation. `mask` sets the mask up and `compare` reads it.
fn class_of_product(mask: &[u32], compare: &[u32]) -> Program {
    let mut words = vec![
        v_mov_sgpr(1, 2),            // v1 = a
        v_mul_legacy_f32(2, 257, 1), // something for the hardware mode to replace
        0x1006_0203,                 // v_mul_f32 v3, s3, v1
    ];
    words.extend_from_slice(mask);
    words.extend_from_slice(compare);
    words.extend([
        v_mov_const(6, 129), // v6 = 1
        0x020A_0C80,         // v_cndmask_b32 v5, 0, v6, vcc
        v_mov_const(0, 0x80),
        global_store(0, 5, 0, 0)[0],
        global_store(0, 5, 0, 0)[1],
        0xBF81_0000,
    ]);
    build(&words, false)
}

/// The three ways a constant mask reaches the compare: a `v_mov_b32` literal, a literal in the
/// VOP3 compare itself, and a scalar move.
fn class_mask_forms(mask: u32) -> [(Vec<u32>, Vec<u32>); 3] {
    [
        (vec![0x7E08_02FF, mask], vec![0x7D10_0903]), // v_cmp_class_f32 vcc, v3, v4
        (vec![], vec![0xD488_006A, 0x0001_FF03, mask]), // v_cmp_class_f32 vcc, v3, literal
        (vec![0xBE88_03FF, mask], vec![0xD488_006A, 0x0000_1103]), // vcc, v3, s8
    ]
}

/// The answers for the four inputs a flushed or unflushed product can be: a denormal of
/// either sign and a zero of either sign.
fn class_answers(module: &SpirvModule) -> [u32; 4] {
    let (min_normal, half, minus_half) = (0x0080_0000, 0x3F00_0000, 0xBF00_0000);
    [
        (min_normal, half),
        (min_normal, minus_half),
        (0, half),
        (0, minus_half),
    ]
    .map(|(a, b)| {
        let mut memory = std::collections::BTreeMap::new();
        let push = [CLASS_OUT as u32, (CLASS_OUT >> 32) as u32, a, b];
        eval_spirv(&module.words, &push, &mut memory);
        memory[&CLASS_OUT]
    })
}

fn emit_class(program: &Program, options: EmitOptions) -> SpirvModule {
    emit_compute_with_options(program, &no_io(), 4, [1, 1, 1], 0, options).unwrap()
}

#[test]
fn class_masks_blind_to_flushing_take_hardware_ftz() {
    // NaN, infinity, NaN or infinity, finite, zero or denormal, every class, none.
    for mask in [0x3, 0x204, 0x207, 0x1F8, 0xF0, 0x3FF, 0] {
        for (set_up, compare) in class_mask_forms(mask) {
            let module = emit_class(&class_of_product(&set_up, &compare), hw_ftz_opts());
            validate_vulkan_spirv("class_hw_ftz", &module.words);
            assert_eq!(
                has_denorm_ftz32(&instructions(&module.words)),
                (true, true),
                "mask {mask:#x}"
            );
            // The interpreter does not flush, so these are the answers with and without it.
            let answers = class_answers(&module);
            assert!(
                answers.iter().all(|&answer| answer == answers[0]),
                "mask {mask:#x} answers {answers:?}"
            );
        }
    }
}

#[test]
fn class_masks_that_tell_denormals_from_zero_stay_in_software() {
    // Denormals, zeros, one of each sign, and mixtures of them.
    for mask in [0x10, 0x80, 0x90, 0x20, 0x40, 0x60, 0x30, 0xC0, 0x70, 0xB0] {
        for (set_up, compare) in class_mask_forms(mask) {
            let program = class_of_product(&set_up, &compare);
            let module = emit_class(&program, hw_ftz_opts());
            assert_eq!(
                module.words,
                emit_class(&program, EmitOptions::default()).words,
                "mask {mask:#x}"
            );
            // A flush could change these answers: the four inputs do not agree.
            let answers = class_answers(&module);
            assert!(
                answers.iter().any(|&answer| answer != answers[0]),
                "mask {mask:#x} answers {answers:?}"
            );
        }
    }
}
