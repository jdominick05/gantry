//! Tests and size measurements for outlining `legacy_mul` and `flush_denormal`.

use super::root::{global_store, root_interp, v_mov_const, v_mov_sgpr};
use super::*;
use std::io::ErrorKind;
use std::process::Command;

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

fn validate_vulkan_spirv(label: &str, words: &[u32]) {
    let tmp = std::env::temp_dir().join(format!(
        "gantry_legacy_mul_{}_{}.spv",
        label,
        std::process::id()
    ));
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    std::fs::write(&tmp, &bytes).expect("write temp spirv");
    let res = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3"])
        .arg(&tmp)
        .output();
    let _ = std::fs::remove_file(&tmp);
    match res {
        Ok(output) => assert!(
            output.status.success(),
            "{label}: spirv-val failed:\n{}",
            String::from_utf8_lossy(&output.stderr)
        ),
        Err(err) if err.kind() == ErrorKind::NotFound => {}
        Err(err) => panic!("{label}: failed to execute spirv-val: {err}"),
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

fn ref_legacy_mad(a: u32, b: u32, c: u32) -> u32 {
    let prod = ref_legacy_mul(a, b);
    let addend = ref_flush_denormal(c);
    let sum = (f32::from_bits(prod) + f32::from_bits(addend)).to_bits();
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

fn legacy_mul_32_module() -> SpirvModule {
    let mut cw = Vec::new();
    cw.push(v_mov_sgpr(1, 2)); // v1 = s2
    cw.push(v_mov_sgpr(2, 3)); // v2 = s3
    for i in 0..32u32 {
        let dst = 4 + (i % 8);
        let lhs = if i % 2 == 0 { 256 + 1 } else { 256 + 2 };
        let rhs = if i % 2 == 0 { 2 } else { 1 };
        cw.push(v_mul_legacy_f32(dst, lhs, rhs));
    }
    cw.push(v_mov_const(0, 0x80)); // v0 = 0
    cw.extend(global_store(0, 4, 0, 0));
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
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit v_mul_legacy_f32");
    validate_vulkan_spirv("legacy_mul_edge", &module.words);

    for &(a, a_name) in EDGE_VALUES {
        for &(b, b_name) in EDGE_VALUES {
            let mut env = root_interp::Env {
                push: vec![OUT as u32, (OUT >> 32) as u32, a, b],
                ..Default::default()
            };
            root_interp::run(&module.words, &mut env);
            let got = env.memory[&OUT];
            let expected = ref_legacy_mul(a, b);
            assert_eq!(
                got, expected,
                "v_mul_legacy_f32({a_name}={a:#010x}, {b_name}={b:#010x}): got {got:#010x}, expected {expected:#010x}"
            );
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
    assert_eq!(program.blocks[0].insts[3].name(), "v_mad_legacy_f32");
    let module = emit_compute(&program, &no_io(), 5, [1, 1, 1]).expect("emit v_mad_legacy_f32");
    validate_vulkan_spirv("legacy_mad_edge", &module.words);

    let insts = instructions(&module.words);
    let nc = no_contraction_ids(&insts);
    assert_eq!(nc.len(), 2, "legacy_mul OpFMul and caller OpFAdd");
    assert!(
        nc.iter()
            .any(|&id| defined_by(&insts, OP_F_MUL, id).is_some()),
        "NoContraction on legacy_mul OpFMul"
    );
    assert!(
        nc.iter()
            .any(|&id| defined_by(&insts, OP_F_ADD, id).is_some()),
        "NoContraction on legacy_mad OpFAdd"
    );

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
            "unfused (1+2^-23)*(1-2^-23)-1",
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
    for &(a, b, c, label) in cases {
        let mut env = root_interp::Env {
            push: vec![OUT as u32, (OUT >> 32) as u32, a, b, c],
            ..Default::default()
        };
        root_interp::run(&module.words, &mut env);
        let got = env.memory[&OUT];
        let expected = ref_legacy_mad(a, b, c);
        assert_eq!(
            got, expected,
            "v_mad_legacy_f32 [{label}]: got {got:#010x}, expected {expected:#010x}"
        );
    }
}

#[test]
fn legacy_mul_32_outlines_to_shared_helpers() {
    let module = legacy_mul_32_module();
    let insts = instructions(&module.words);
    validate_vulkan_spirv("legacy_mul_32", &module.words);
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
