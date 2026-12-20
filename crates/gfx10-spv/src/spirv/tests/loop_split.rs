//! End-to-end semantic and `spirv-val` regression tests for two-entry
//! irreducible loop splitting (`split_irreducible` cost heuristic).

use super::root::root_interp;
use super::*;
use std::process::Command;

const S_ENDPGM: u32 = 0xBF81_0000;

const fn s_mov_imm(sdst: u32, imm: u32) -> u32 {
    0xBE80_0380 | (sdst << 16) | imm
}

const fn s_add_u32_imm(sdst: u32, ssrc0: u32, imm: u32) -> u32 {
    0x8000_8000 | (sdst << 16) | (imm << 8) | ssrc0
}

const fn s_add_u32_ssrc(sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | (sdst << 16) | (ssrc1 << 8) | ssrc0
}

const fn s_mul_i32_imm(sdst: u32, ssrc0: u32, imm: u32) -> u32 {
    0x9300_8000 | (sdst << 16) | (imm << 8) | ssrc0
}

const fn s_xor_b32_lit(sdst: u32, ssrc0: u32, lit: u32) -> [u32; 2] {
    [0x8900_FF00 | (sdst << 16) | ssrc0, lit]
}

const fn s_and_b32_imm(sdst: u32, ssrc0: u32, imm: u32) -> u32 {
    0x8700_8000 | (sdst << 16) | (imm << 8) | ssrc0
}

const fn s_cmp_eq_u32_imm(ssrc0: u32, imm: u32) -> u32 {
    0xBF06_8000 | (imm << 8) | ssrc0
}

const fn s_cmp_ge_u32(ssrc0: u32, ssrc1: u32) -> u32 {
    0xBF09_0000 | (ssrc1 << 8) | ssrc0
}

const fn s_branch(simm16: i16) -> u32 {
    0xBF82_0000 | (simm16 as u16 as u32)
}

const fn s_cbranch_scc0(simm16: i16) -> u32 {
    0xBF84_0000 | (simm16 as u16 as u32)
}

const fn s_cbranch_scc1(simm16: i16) -> u32 {
    0xBF85_0000 | (simm16 as u16 as u32)
}

/// Validates a SPIR-V module with `spirv-val --target-env vulkan1.3`.
/// Matches `tests::dump_module`: only skips when `spirv-val` is not found;
/// panics on any spawn error or non-zero exit status.
fn validate_vulkan_spirv(name: &str, words: &[u32]) {
    let path = std::env::temp_dir().join(format!(
        "gantry_loop_split_{name}_{}.spv",
        std::process::id()
    ));
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(&path, bytes).expect("write temp spirv");
    let output = match Command::new("spirv-val")
        .arg("--target-env")
        .arg("vulkan1.3")
        .arg(&path)
        .output()
    {
        Ok(output) => output,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let _ = std::fs::remove_file(&path);
            return;
        }
        Err(error) => {
            let _ = std::fs::remove_file(&path);
            panic!("{name}: cannot run spirv-val: {error}");
        }
    };
    let _ = std::fs::remove_file(&path);
    assert!(
        output.status.success(),
        "{name}: spirv-val --target-env vulkan1.3 rejected the module:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// Reference Rust simulation of the synthetic asymmetric two-entry loop ISA.
fn reference_sim(enter_via_a: bool, trip_limit: u32) -> u32 {
    let mut acc: u32 = 10;
    let mut iter: u32 = 0;
    let mut at_a = enter_via_a;
    loop {
        if at_a {
            // Entry A (short peeled entry, 1 block / 1 instruction).
            acc = acc.wrapping_add(3);
        }
        // Entry B (start of larger 3-block loop body).
        acc = acc.wrapping_mul(5);
        acc = acc.wrapping_add(7);
        if iter >= trip_limit {
            return acc;
        }
        // Body B2.
        iter = iter.wrapping_add(1);
        acc ^= 0x5A;
        acc = acc.wrapping_add(iter);
        if (iter & 1) == 0 {
            // Body B3.
            acc = acc.wrapping_add(13);
        }
        at_a = true;
    }
}

#[test]
fn asymmetric_two_entry_loop_splits_cheaper_entry_validates_and_matches_ref() {
    // Inputs via RootBlock push constants:
    //   s0: entry selector (0 -> Entry A, non-zero -> Entry B directly)
    //   s1: trip count limit N
    //   s[2:3]: 64-bit output buffer base address
    let xor = s_xor_b32_lit(4, 4, 0x5A);
    let words = [
        // Block 0 (offset 0x00)
        s_mov_imm(4, 10),       // 0: s4 = 10 (acc)
        s_mov_imm(5, 0),        // 1: s5 = 0  (iter)
        s_cmp_eq_u32_imm(0, 0), // 2: scc = (s0 == 0)
        s_cbranch_scc1(1),      // 3: -> Entry A (word 5, offset 0x14)
        // Bypass block (offset 0x10)
        s_branch(1), // 4: -> Entry B (word 6, offset 0x18)
        // Entry A (offset 0x14): short peeled entry (1 block, 1 instruction)
        s_add_u32_imm(4, 4, 3), // 5: acc += 3; falls through to Entry B
        // Entry B (offset 0x18): start of larger loop body
        s_mul_i32_imm(4, 4, 5), // 6: acc *= 5
        s_add_u32_imm(4, 4, 7), // 7: acc += 7
        s_cmp_ge_u32(5, 1),     // 8: scc = (iter >= s1)
        s_cbranch_scc1(9),      // 9: -> Exit (word 19, offset 0x4C)
        // Body B2 (offset 0x28)
        s_add_u32_imm(5, 5, 1),  // 10: iter += 1
        xor[0],                  // 11: acc ^= 0x5A
        xor[1],                  // 12: lit 0x5A
        s_add_u32_ssrc(4, 4, 5), // 13: acc += iter
        s_and_b32_imm(6, 5, 1),  // 14: s6 = iter & 1
        s_cmp_eq_u32_imm(6, 0),  // 15: scc = ((iter & 1) == 0)
        s_cbranch_scc0(-12),     // 16: odd -> Entry A (word 5)
        // Body B3 (offset 0x44)
        s_add_u32_imm(4, 4, 13), // 17: acc += 13
        s_branch(-14),           // 18: -> Entry A (word 5)
        // Exit (offset 0x4C)
        0x7E00_0280, // 19: v_mov_b32 v0, 0
        0x7E02_0204, // 20: v_mov_b32 v1, s4
        0xDC70_8000, // 21: global_store_dword v0, v1, s[2:3]
        0x0002_0100, // 22
        S_ENDPGM,    // 23
    ];

    let program = build(&words, false);

    // 1. Verify split_irreducible cloned the shorter Entry A (0x14), not the
    //    larger Entry B region (0x18, 0x28, 0x44).
    const ENTRY_A_OFF: usize = 0x14;
    const ENTRY_B_OFF: usize = 0x18;
    const BODY_B2_OFF: usize = 0x28;
    const BODY_B3_OFF: usize = 0x44;
    let count_off = |off: usize| program.blocks.iter().filter(|b| b.offset == off).count();
    assert_eq!(count_off(ENTRY_A_OFF), 2, "Entry A must be cloned once");
    assert_eq!(count_off(ENTRY_B_OFF), 1, "Entry B must not be cloned");
    assert_eq!(count_off(BODY_B2_OFF), 1, "Body B2 must not be cloned");
    assert_eq!(count_off(BODY_B3_OFF), 1, "Body B3 must not be cloned");
    assert_eq!(
        program.blocks.len(),
        8,
        "7 original blocks + 1 cloned Entry A (cloning Entry B region would yield 10)"
    );
    let cloned_entry_a = program
        .blocks
        .iter()
        .filter(|b| b.offset == ENTRY_A_OFF)
        .nth(1)
        .expect("cloned Entry A block");
    assert_eq!(
        cloned_entry_a.insts.len(),
        1,
        "only the 1 instruction in Entry A should be duplicated"
    );

    // 2. Compile via emit_compute_root and validate with spirv-val --target-env vulkan1.3.
    let root = RootBlock::layout(&[RootShape::Constants(2), RootShape::Table(1)], false)
        .expect("root layout");
    let bindings = vec![
        (0, SgprBinding::Constant { field: 0, dword: 0 }),
        (1, SgprBinding::Constant { field: 0, dword: 1 }),
        (2, SgprBinding::TableLo { field: 1, range: 0 }),
        (3, SgprBinding::TableHi { field: 1, range: 0 }),
    ];
    let module = emit_compute_root(&program, &no_io(), &root, &bindings, [1, 1, 1], 0)
        .expect("emit compute root");
    validate_vulkan_spirv("asymmetric_two_entry_loop", &module.words);

    // 3. Semantic equivalence via root_interp for both entry paths across
    //    trip counts 0, 1, 2, 3, 5, and 8.
    const OUT_BASE: u64 = 0x0000_0002_0000_4000;
    for enter_sel in [0u32, 1u32] {
        for trip_limit in [0u32, 1, 2, 3, 5, 8] {
            let expected = reference_sim(enter_sel == 0, trip_limit);
            let mut env = root_interp::Env {
                push: vec![
                    enter_sel,
                    trip_limit,
                    OUT_BASE as u32,
                    (OUT_BASE >> 32) as u32,
                ],
                ..Default::default()
            };
            root_interp::run(&module.words, &mut env);
            assert_eq!(
                env.memory.get(&OUT_BASE).copied(),
                Some(expected),
                "enter_sel={enter_sel} trip_limit={trip_limit}"
            );
        }
    }
}
