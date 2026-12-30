//! What a legacy multiply becomes under hardware FTZ, by what its operand fields say.
//! The values are checked on a device by the `fidelity` demo of `gantry-host`.

use std::sync::atomic::{AtomicUsize, Ordering};

use super::root::{global_store, v_mov_const, v_mov_sgpr};
use super::*;

const OP_F_MUL: u32 = 133;
const OP_F_ORD_EQUAL: u32 = 180;
const OP_U_LESS_THAN: u32 = 176;

/// `v_mul_legacy_f32 v4, src0, v<vsrc1>`, then store `v4` at the pushed address.
fn one_multiply(src0: u32, literal: Option<u32>, vsrc1: u32) -> Vec<u32> {
    let mut words = vec![
        v_mov_sgpr(1, 2),
        v_mov_sgpr(2, 3),
        (0x07 << 25) | (4 << 17) | (vsrc1 << 9) | src0,
    ];
    words.extend(literal);
    words.push(v_mov_const(0, 0x80));
    words.extend(global_store(0, 4, 0, 0));
    words.push(0xBF81_0000);
    words
}

fn emit(words: &[u32], mode: F32DenormMode) -> Vec<u32> {
    let program = build(words, false);
    let options = EmitOptions::default().with_f32_denorm_mode(mode);
    let module = emit_compute_with_options(&program, &no_io(), 4, [1, 1, 1], 0, options)
        .expect("emit legacy multiply");
    // The validator's file is named after the label, and tests run at once.
    static LABELS: AtomicUsize = AtomicUsize::new(0);
    let label = format!("legacy_form_{}", LABELS.fetch_add(1, Ordering::Relaxed));
    validate_vulkan_spirv(&label, &module.words);
    module.words
}

fn count(words: &[u32], opcode: u32) -> usize {
    instructions(words)
        .iter()
        .filter(|(op, _)| *op == opcode)
        .count()
}

fn result(words: &[u32], x: f32, y: f32) -> u32 {
    let mut memory = std::collections::BTreeMap::new();
    let push = [0x1000, 0, x.to_bits(), y.to_bits()];
    eval_spirv(words, &push, &mut memory);
    memory[&0x1000]
}

const INPUTS: [f32; 8] = [
    0.0,
    -0.0,
    1.0,
    -2.5,
    f32::MIN_POSITIVE,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::NAN,
];

/// The DX9 rule on operands without denormals.
fn legacy(x: f32, y: f32) -> f32 {
    if x == 0.0 || y == 0.0 {
        0.0
    } else {
        let product = x * y;
        if product != 0.0 && product.abs() < f32::MIN_POSITIVE {
            0.0f32.copysign(product)
        } else {
            product
        }
    }
}

fn check(words: &[u32], label: &str, factor: impl Fn(f32) -> f32) {
    for x in INPUTS {
        for y in INPUTS {
            let want = legacy(x, factor(y));
            // The evaluator keeps a denormal product.
            if want == 0.0 && x.abs() == f32::MIN_POSITIVE {
                continue;
            }
            let got = result(words, x, y);
            assert!(
                got == want.to_bits() || want.is_nan() && f32::from_bits(got).is_nan(),
                "{label}: {x} {y}: {got:#010x}, expected {:#010x}",
                want.to_bits()
            );
        }
    }
}

#[test]
fn unknown_factors_call_the_helper_with_float_compares() {
    let words = emit(
        &one_multiply(256 + 1, None, 2),
        F32DenormMode::HardwareFtz32,
    );
    assert_eq!(count(&words, OP_FUNCTION), 2);
    assert_eq!(count(&words, OP_F_ORD_EQUAL), 2);
    assert_eq!(count(&words, OP_F_MUL), 1);
    check(&words, "unknown", |y| y);
}

#[test]
fn a_constant_zero_factor_needs_no_multiply() {
    // Inline +0.0, and a literal denormal, which the instruction reads as zero.
    for words in [
        one_multiply(128, None, 1),
        one_multiply(255, Some(0x8000_0001), 1),
    ] {
        let words = emit(&words, F32DenormMode::HardwareFtz32);
        assert_eq!(count(&words, OP_FUNCTION), 1);
        assert_eq!(count(&words, OP_F_MUL), 0);
        check(&words, "zero", |_| 0.0);
    }
}

#[test]
fn a_constant_factor_needs_one_test_and_no_helper() {
    // Inline 2.0 and a literal -0.5.
    for (words, factor) in [
        (one_multiply(244, None, 1), 2.0),
        (one_multiply(255, Some(0xBF00_0000), 1), -0.5),
    ] {
        let words = emit(&words, F32DenormMode::HardwareFtz32);
        assert_eq!(count(&words, OP_FUNCTION), 1);
        assert_eq!(count(&words, OP_F_MUL), 1);
        assert_eq!(count(&words, OP_U_LESS_THAN), 1);
        assert_eq!(count(&words, OP_F_ORD_EQUAL), 0);
        // `x * c` is what `legacy(x, c)` gives for every finite c that is not zero.
        check(&words, "constant", move |_| factor);
    }
}

#[test]
fn the_same_factor_twice_is_one_multiply() {
    let words = emit(
        &one_multiply(256 + 1, None, 1),
        F32DenormMode::HardwareFtz32,
    );
    assert_eq!(count(&words, OP_FUNCTION), 1);
    assert_eq!(count(&words, OP_F_MUL), 1);
    assert_eq!(count(&words, OP_F_ORD_EQUAL), 0);
    for x in INPUTS {
        if x.abs() == f32::MIN_POSITIVE {
            continue;
        }
        let want = legacy(x, x);
        let got = result(&words, x, 0.0);
        assert!(got == want.to_bits() || want.is_nan() && f32::from_bits(got).is_nan());
    }
}

/// An infinite constant is not a factor the shortcut may take: `0.0 * inf` is `+0.0` here.
#[test]
fn an_infinite_constant_goes_to_the_helper() {
    let words = emit(
        &one_multiply(255, Some(0x7F80_0000), 1),
        F32DenormMode::HardwareFtz32,
    );
    assert_eq!(count(&words, OP_FUNCTION), 2);
    check(&words, "infinity", |_| f32::INFINITY);
}

#[test]
fn software_mode_keeps_the_helper_for_every_operand() {
    for words in [one_multiply(244, None, 1), one_multiply(256 + 1, None, 1)] {
        let words = emit(&words, F32DenormMode::Software);
        // flush_denormal, legacy_mul and the entry point.
        assert_eq!(count(&words, OP_FUNCTION), 3);
        assert_eq!(count(&words, OP_F_ORD_EQUAL), 0);
    }
}

/// A multiply whose result nothing reads is normally not emitted, but this one has a
/// decorated id, which has to be defined.
#[test]
fn an_unread_multiply_at_its_site_still_defines_its_product() {
    let mut words = one_multiply(256 + 1, None, 2);
    // v_mul_legacy_f32 v5, v1, v1 before the store: nothing reads v5.
    words.insert(3, (0x07 << 25) | (5 << 17) | (1 << 9) | (256 + 1));
    emit(&words, F32DenormMode::HardwareFtz32);
}
