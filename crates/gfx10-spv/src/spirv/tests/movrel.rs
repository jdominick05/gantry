//! Relative VGPR addressing (`v_movrels_b32` / `v_movreld_b32`) and
//! `v_swap_b32` (#387), checked against the RDNA2 ISA by executing the
//! emitted modules with the interpreter in `tests/mod.rs`.
//!
//! The rules pinned from the ISA text:
//! - section 6.6 / 12.8: `v_movrels_b32 vD, vS` is `vD = VGPR[S + M0]`,
//!   `v_movreld_b32 vD, vS` is `VGPR[D + M0] = vS`, M0 an unsigned index
//!   (sections 3.7 and 5.7), one per wavefront;
//! - section 6.2.2: a thread writes a result only if its EXEC bit is set,
//!   so both writes keep the old register on lanes EXEC switched off;
//! - sections 3.6.1 / 6.2.6: an out-of-range source VGPR reads VGPR0 and
//!   an out-of-range destination writes nothing;
//! - section 12.8 (`v_swap_b32`): `tmp = D; D = S0; S0 = tmp`, likewise
//!   under EXEC; modifiers are not supported on any of the three.

use super::*;
use std::collections::BTreeMap;

const fn vop1(op: u32, dst: u32, src: u32) -> u32 {
    0x7E00_0000 | dst << 17 | op << 9 | src
}

const fn vop2(op: u32, dst: u32, src0: u32, src1: u32) -> u32 {
    op << 25 | dst << 17 | src1 << 9 | src0
}

const fn sop1(op: u32, dst: u32, src: u32) -> u32 {
    0xBE80_0000 | dst << 16 | op << 8 | src
}

const fn sopk(op: u32, dst: u32, imm: i16) -> u32 {
    0xB000_0000 | op << 23 | dst << 16 | (imm as u16 as u32)
}

/// `v_mov_b32 v{dst}, {imm}` for an inline constant argument (0..64).
const fn vmov(dst: u32, imm: u32) -> u32 {
    vop1(1, dst, 128 + imm)
}

/// `v_mov_b32 v{dst}, lit({bits})` (two words).
const fn vmovlit(dst: u32, bits: u32) -> [u32; 2] {
    [vop1(1, dst, 255), bits]
}

/// `s_mov_b32 m0, {imm}` for an inline constant argument (0..64).
const fn smovm0(imm: u32) -> u32 {
    sop1(3, 124, 128 + imm)
}

const fn store(addr: u32, data: u32) -> [u32; 2] {
    [0xDC70_8000, data << 8 | addr]
}

const END: u32 = 0xBF81_0000;

fn build_n(words: &[u32], vgprs: u16) -> Program {
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    crate::ir::build(&code, false, vgprs).expect("decode")
}

fn emit(name: &str, program: &Program, io: &Io, local: [u32; 3]) -> SpirvModule {
    let module = emit_compute(program, io, 2, local)
        .unwrap_or_else(|error| panic!("{name}: emit: {error:?}"));
    dump_module(name, &module.words);
    module
}

/// Run one lane and return the stored dwords at `0x1000 + 4 * i`.
fn run1(name: &str, words: &[u32], vgprs: u16, count: usize) -> Vec<u32> {
    let program = build_n(words, vgprs);
    let module = emit(name, &program, &no_io(), [1, 1, 1]);
    let mut mem = BTreeMap::new();
    eval_spirv(&module.words, &[0x1000, 0], &mut mem);
    (0..count).map(|i| mem[&(0x1000 + 4 * i as u64)]).collect()
}

/// Save EXEC, narrow it to lanes whose thread id is below 2, run the body
/// between the markers, then restore EXEC (the wave.rs idiom).
const SAVE_EXEC: u32 = 0xBE8C_047E; // s_mov_b64 s[12:13], exec
const NARROW_LT2: u32 = 0x7DA8_0082; // v_cmpx_gt_u32 exec, 2, v0
const RESTORE_EXEC: u32 = 0xBEFE_040C; // s_mov_b64 exec, s[12:13]
/// `v_lshlrev_b32 v1, 2, v0`: the per-lane byte address `lane * 4`.
const LANE_ADDR: u32 = vop2(0x1A, 1, 130, 0);

fn store_lane(data: u32) -> [u32; 2] {
    store(1, data)
}

#[test]
fn movrels_with_a_constant_m0_reads_the_indexed_register() {
    // v0 = 55 ; v2 = 10, v3 = 20, v4 = 30, v6 = 40 (v5 is the store address)
    // m0 = 2 ; v_movrels_b32 v7, v2 -> v7 = v4 = 30 ; store v7 at 0
    // m0 = 0 ; v_movrels_b32 v7, v2 -> v7 = v2 = 10 ; store v7 at 4
    let mut w = vec![
        vmov(0, 55),
        vmov(2, 10),
        vmov(3, 20),
        vmov(4, 30),
        vmov(6, 40),
        smovm0(2),
        vop1(67, 7, 256 + 2),
        vmov(5, 0),
    ];
    w.extend(store(5, 7));
    w.push(smovm0(0));
    w.push(vop1(67, 7, 256 + 2));
    w.push(vmov(5, 4));
    w.extend(store(5, 7));
    w.push(END);
    let program = build_n(&w, 16);
    assert_eq!(program.blocks[0].insts[6].name(), "v_movrels_b32");
    let module = emit("movrel_const_read", &program, &no_io(), [1, 1, 1]);
    let mut mem = BTreeMap::new();
    eval_spirv(&module.words, &[0x1000, 0], &mut mem);
    assert_eq!(mem[&0x1000], 30);
    assert_eq!(mem[&0x1004], 10);
}

#[test]
fn movrel_loop_sums_the_array_it_indexes() {
    // v8..v11 = 10, 20, 30, 40 ; v12 = 0 (sum) ; s4 = 0 (i)
    // loop: if !(i <u 4) exit; m0 = i; v13 = VGPR[8 + m0]; v12 += v13; i++
    // store v12 at 0 -> 100
    let w = vec![
        vmov(8, 10),
        vmov(9, 20),
        vmov(10, 30),
        vmov(11, 40),
        vmov(12, 0),
        sopk(0, 4, 0),                                              // s_movk_i32 s4, 0
        0xBF00_0000 | 0x0A << 16 | 132 << 8 | 4,                    // loop: s_cmp_lt_u32 s4, 4
        0xBF80_0000 | 4 << 16 | 5,    // s_cbranch_scc0 -> exit (word 13)
        sop1(3, 124, 4),              // s_mov_b32 m0, s4
        vop1(67, 13, 256 + 8),        // v_movrels_b32 v13, v8
        vop2(0x25, 12, 256 + 12, 13), // v_add_nc_u32 v12, v12, v13
        sopk(15, 4, 1),               // s_addk_i32 s4, 1
        0xBF80_0000 | 2 << 16 | (0xFFF9u16 as i32 as u32 & 0xFFFF), // s_branch -> loop
        vmov(5, 0),
    ];
    let mut w = w;
    w.extend(store(5, 12));
    w.push(END);
    let program = build_n(&w, 16);
    assert!(
        program
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|inst| inst.name() == "v_movrels_b32")
    );
    let module = emit("movrel_loop_sum", &program, &no_io(), [1, 1, 1]);
    let mut mem = BTreeMap::new();
    eval_spirv(&module.words, &[0x1000, 0], &mut mem);
    assert_eq!(mem[&0x1000], 100, "10 + 20 + 30 + 40 over the loop index");
}

#[test]
fn movrel_loop_fills_the_array_it_indexes() {
    // v8..v11 = 0 ; v12 = 100 ; s4 = 0
    // loop: if !(i <u 4) exit; m0 = i; v13 = 100 + i; VGPR[8 + m0] = v13; i++
    // store v8..v11 at 0, 4, 8, 12 -> 100, 101, 102, 103
    let mut w = vec![vmov(8, 0), vmov(9, 0), vmov(10, 0), vmov(11, 0)];
    w.extend(vmovlit(12, 100));
    w.push(sopk(0, 4, 0));
    w.push(0xBF00_0000 | 0x0A << 16 | 132 << 8 | 4); // loop: s_cmp_lt_u32 s4, 4
    w.push(0xBF80_0000 | 4 << 16 | 5); // s_cbranch_scc0 -> exit
    w.push(sop1(3, 124, 4)); // s_mov_b32 m0, s4
    w.push(vop2(0x25, 13, 4, 12)); // v_add_nc_u32 v13, s4, v12
    w.push(vop1(66, 8, 256 + 13)); // v_movreld_b32 v8, v13
    w.push(sopk(15, 4, 1));
    w.push(0xBF80_0000 | 2 << 16 | (0xFFF9u16 as i32 as u32 & 0xFFFF));
    for (offset, reg) in [(0u32, 8u32), (4, 9), (8, 10), (12, 11)] {
        w.push(vmov(5, offset));
        w.extend(store(5, reg));
    }
    w.push(END);
    let program = build_n(&w, 16);
    assert_eq!(
        program
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .find(|inst| inst.name() == "v_movreld_b32")
            .map(|inst| inst.name()),
        Some("v_movreld_b32")
    );
    let module = emit("movrel_loop_fill", &program, &no_io(), [1, 1, 1]);
    let mut mem = BTreeMap::new();
    eval_spirv(&module.words, &[0x1000, 0], &mut mem);
    let got: Vec<u32> = (0..4).map(|i| mem[&(0x1000 + 4 * i)]).collect();
    assert_eq!(got, [100, 101, 102, 103]);
}

#[test]
fn an_out_of_range_relative_source_reads_vgpr0_and_destination_writes_nothing() {
    // 8 VGPRs. v0 = 55 ; v2 = 10, v3 = 20, v4 = 30, v7 = 50
    // m0 = 9: v_movrels_b32 v1, v2 reads VGPR0 (55), not VGPR[11]
    // m0 = -1: v_movreld_b32 v2, v4 writes nothing, v2 stays 10
    let mut w = vec![
        vmov(0, 55),
        vmov(2, 10),
        vmov(3, 20),
        vmov(4, 30),
        vmov(7, 50),
        smovm0(9),
        vop1(67, 1, 256 + 2),
        vmov(5, 0),
    ];
    w.extend(store(5, 1));
    w.push(sopk(0, 124, -1)); // s_movk_i32 m0, -1
    w.push(vop1(66, 2, 256 + 4)); // v_movreld_b32 v2, v4 (out of range)
    w.push(vmov(5, 4));
    w.extend(store(5, 2));
    w.push(vmov(5, 8));
    w.extend(store(5, 7));
    w.push(END);
    let got = run1("movrel_out_of_range", &w, 8, 3);
    assert_eq!(got, [55, 10, 50]);
}

#[test]
fn a_relative_write_under_narrowed_exec_changes_only_active_lanes() {
    // v3 = 10, v4 = 20, v6 = 99 ; under EXEC (lanes < 2): m0 = 1,
    // v_movreld_b32 v3, v6 writes v4 := 99 on active lanes only.
    let mut w = vec![vmov(3, 10), vmov(4, 20)];
    w.extend(vmovlit(6, 99));
    w.push(SAVE_EXEC);
    w.push(NARROW_LT2);
    w.push(smovm0(1));
    w.push(vop1(66, 3, 256 + 6));
    w.push(RESTORE_EXEC);
    w.push(LANE_ADDR);
    w.extend(store_lane(4));
    w.push(END);
    let program = build_n(&w, 16);
    let module = emit(
        "movrel_exec_write",
        &program,
        &thread_id_io(&program),
        [32, 1, 1],
    );
    let mut mem = BTreeMap::new();
    eval_spirv_wave(&module.words, &[0x1000, 0], 8, &mut mem);
    let got: Vec<u32> = (0..8).map(|lane| mem[&(0x1000 + lane * 4)]).collect();
    assert_eq!(got, [99, 99, 20, 20, 20, 20, 20, 20]);
}

#[test]
fn a_relative_read_under_narrowed_exec_keeps_the_old_destination() {
    // v3 = 10, v4 = 20, v6 = 77 ; under EXEC (lanes < 2): m0 = 1,
    // v_movrels_b32 v6, v3 reads v4 (20); inactive lanes keep 77.
    let mut w = vec![vmov(3, 10), vmov(4, 20)];
    w.extend(vmovlit(6, 77));
    w.push(SAVE_EXEC);
    w.push(NARROW_LT2);
    w.push(smovm0(1));
    w.push(vop1(67, 6, 256 + 3));
    w.push(RESTORE_EXEC);
    w.push(LANE_ADDR);
    w.extend(store_lane(6));
    w.push(END);
    let program = build_n(&w, 16);
    let module = emit(
        "movrel_exec_read",
        &program,
        &thread_id_io(&program),
        [32, 1, 1],
    );
    let mut mem = BTreeMap::new();
    eval_spirv_wave(&module.words, &[0x1000, 0], 8, &mut mem);
    let got: Vec<u32> = (0..8).map(|lane| mem[&(0x1000 + lane * 4)]).collect();
    assert_eq!(got, [20, 20, 77, 77, 77, 77, 77, 77]);
}

#[test]
fn v_swap_exchanges_both_registers_and_nothing_under_narrowed_exec() {
    // One lane: v3 = 10, v4 = 20; v_swap_b32 v3, v4; store both.
    let mut w = vec![vmov(3, 10), vmov(4, 20), vop1(101, 3, 256 + 4), vmov(5, 0)];
    w.extend(store(5, 3));
    w.push(vmov(5, 4));
    w.extend(store(5, 4));
    // A self-swap is a no-op: v3 = 10 again is wrong here (it is 20 after
    // the swap), so swap v3 with itself and store it unchanged at 8.
    w.push(vop1(101, 3, 256 + 3));
    w.push(vmov(5, 8));
    w.extend(store(5, 3));
    w.push(END);
    assert_eq!(run1("swap_plain", &w, 16, 3), [20, 10, 20]);

    // Narrowed EXEC: active lanes (< 2) swap, the rest keep both registers.
    let mut w = vec![
        vmov(3, 10),
        vmov(4, 20),
        SAVE_EXEC,
        NARROW_LT2,
        vop1(101, 3, 256 + 4),
        RESTORE_EXEC,
        LANE_ADDR,
    ];
    w.extend(store_lane(3));
    w.push(END);
    let program = build_n(&w, 16);
    let module = emit("swap_exec", &program, &thread_id_io(&program), [32, 1, 1]);
    let mut mem = BTreeMap::new();
    eval_spirv_wave(&module.words, &[0x1000, 0], 8, &mut mem);
    let got: Vec<u32> = (0..8).map(|lane| mem[&(0x1000 + lane * 4)]).collect();
    assert_eq!(got, [20, 20, 10, 10, 10, 10, 10, 10]);
}

#[test]
fn the_two_index_relative_forms_are_refused_by_name() {
    for (op, name) in [
        (68u32, "v_movrelsd_b32"),
        (72, "v_movrelsd_2_b32"),
        (104, "v_swaprel_b32"),
    ] {
        let words = [vmov(3, 10), vop1(op, 3, 256 + 4), END];
        let program = build_n(&words, 16);
        assert_eq!(program.blocks[0].insts[1].name(), name, "encoding check");
        assert_eq!(compute_refusal(&program, 2), name);
    }
}

#[test]
fn a_relative_move_modifier_and_a_non_uniform_m0_are_refused_by_name() {
    // A negated movrel (a VOP3 modifier the ISA does not support here).
    let words = [vmov(3, 10), smovm0(1), vop1(67, 6, 256 + 3), END];
    let mut program = build_n(&words, 16);
    let index = program.blocks[0]
        .insts
        .iter()
        .position(|inst| inst.name() == "v_movrels_b32")
        .expect("movrels");
    if let Fields::Valu(v) = &mut program.blocks[0].insts[index].fields {
        v.neg = 1;
    }
    assert_eq!(compute_refusal(&program, 2), "valu modifier");

    // An M0 a lane computed: the s_mov_b32 that writes M0 is given the
    // lane-varying v0 value as a read, the hand-built shape the analysis
    // sees. The relative move then has no wave-uniform index.
    let words = [
        vmov(0, 3),
        sop1(3, 4, 129),
        sop1(3, 124, 4),
        vop1(67, 6, 256 + 3),
        END,
    ];
    let mut program = build_n(&words, 16);
    let v0_value = program.blocks[0].insts[0].writes[0].1;
    program.blocks[0].insts[2].reads.push((Reg::V(0), v0_value));
    assert_eq!(compute_refusal(&program, 2), "movrel m0 non-uniform");
}

#[test]
fn one_loop_both_reads_and_writes_through_m0() {
    // One loop with M0 = i doing both directions per iteration:
    //   t = A[i]        (v_movrels_b32 v13, v8)
    //   t = t + 1
    //   B[i] = t        (v_movreld_b32 v16, v13)
    //   sum += t
    // with A = [10, 20, 30, 40] in v8..v11 and B in v16..v19.
    let a = [10u32, 20, 30, 40];
    let want_b: Vec<u32> = a.iter().map(|x| x + 1).collect();
    let want_sum: u32 = want_b.iter().sum();
    let mut w = vec![
        vmov(8, a[0]),
        vmov(9, a[1]),
        vmov(10, a[2]),
        vmov(11, a[3]),
        vmov(14, 0),
        sopk(0, 4, 0),                           // s_movk_i32 s4, 0
        0xBF00_0000 | 0x0A << 16 | 132 << 8 | 4, // loop: s_cmp_lt_u32 s4, 4
        0xBF80_0000 | 4 << 16 | 7,               // s_cbranch_scc0 -> exit
        sop1(3, 124, 4),                         // s_mov_b32 m0, s4
        vop1(67, 13, 256 + 8),                   // v_movrels_b32 v13, v8
        vop2(0x25, 13, 129, 13),                 // v_add_nc_u32 v13, 1, v13
        vop1(66, 16, 256 + 13),                  // v_movreld_b32 v16, v13
        vop2(0x25, 14, 256 + 14, 13),            // v_add_nc_u32 v14, v14, v13
        sopk(15, 4, 1),                          // s_addk_i32 s4, 1
        0xBF80_0000 | 2 << 16 | 0xFFF7,          // s_branch -> loop
    ];
    for (offset, reg) in [(0u32, 16u32), (4, 17), (8, 18), (12, 19), (16, 14)] {
        w.push(vmov(5, offset));
        w.extend(store(5, reg));
    }
    w.push(END);
    let program = build_n(&w, 24);
    let names: Vec<&str> = program
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .map(|inst| inst.name())
        .collect();
    assert!(names.contains(&"v_movrels_b32") && names.contains(&"v_movreld_b32"));
    let module = emit("movrel_loop_read_write", &program, &no_io(), [1, 1, 1]);
    let mut mem = BTreeMap::new();
    eval_spirv(&module.words, &[0x1000, 0], &mut mem);
    let got_b: Vec<u32> = (0..4).map(|i| mem[&(0x1000 + 4 * i)]).collect();
    assert_eq!(got_b, want_b);
    assert_eq!(mem[&(0x1000 + 16)], want_sum);
}

/// The `alu` demo's #387 section, word for word (`bin/alu.rs`): over the
/// demo's 8 VGPRs, a constant-M0 read, a write/read round trip, a swap and
/// a relative write under EXEC=0 store 30, 99, 99, 10 and 99.
#[test]
fn the_alu_demo_section_matches_a_model() {
    let words = [
        0x7E04_028Au32, // v_mov_b32 v2, 10
        0x7E06_0294,    // v_mov_b32 v3, 20
        0x7E08_029E,    // v_mov_b32 v4, 30
        0xBEFC_0382,    // s_mov_b32 m0, 2
        0x7E0C_8702,    // v_movrels_b32 v6, v2
        0x7E0A_02FF,
        212,
        0xDC70_8000,
        0x0000_0605,
        0x7E0C_02FF,
        99,
        0xBEFC_0381,
        0x7E04_8506, // v_movreld_b32 v2, v6
        0x7E0C_8702,
        0x7E0A_02FF,
        216,
        0xDC70_8000,
        0x0000_0605,
        0x7E04_CB03, // v_swap_b32 v2, v3
        0x7E0A_02FF,
        220,
        0xDC70_8000,
        0x0000_0205,
        0x7E0A_02FF,
        224,
        0xDC70_8000,
        0x0000_0305,
        0xBE8E_047E,
        0x7E02_0280,
        0x7DA4_0281,
        0xBEFC_0380,
        0x7E04_8504,
        0xBEFE_040E,
        0x7E0A_02FF,
        228,
        0xDC70_8000,
        0x0000_0205,
        END,
    ];
    let program = build_n(&words, 8);
    let names: Vec<&str> = program
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .map(|inst| inst.name())
        .collect();
    for want in ["v_movrels_b32", "v_movreld_b32", "v_swap_b32"] {
        assert!(names.contains(&want), "demo section decodes a {want}");
    }
    let module = emit("movrel_demo_section", &program, &no_io(), [1, 1, 1]);
    let mut mem = BTreeMap::new();
    eval_spirv(&module.words, &[0x1000, 0], &mut mem);
    let got: Vec<u32> = [212u64, 216, 220, 224, 228]
        .iter()
        .map(|off| mem[&(0x1000 + off)])
        .collect();
    assert_eq!(got, [30, 99, 99, 10, 99]);
}

/// `exp mrt0, v6, v6, v6, v6 done vm` (the graphics tests' encoding).
const fn exp_mrt0() -> [u32; 2] {
    [
        0xF800_0000 | (1 << 12) | (1 << 11) | 0xF,
        (6 << 24) | (6 << 16) | (6 << 8) | 6,
    ]
}

#[test]
fn relative_addressing_in_a_fragment_program_is_refused_by_name() {
    // The Codex scenario's shape: a window register written under entry
    // EXEC, EXEC widened, then a relative write whose preserved registers
    // keep their old values. The helper-lane analyses cannot see those old
    // window reads as operands, so the whole family is refused in Fragment
    // (the compute consumer is unaffected and stays word-identical).
    for (op, movrel) in [
        (66u32, vop1(66, 5, 256 + 3)), // v_movreld_b32 v5, v3
        (67, vop1(67, 6, 256 + 5)),    // v_movrels_b32 v6, v5
        (101, vop1(101, 5, 256 + 3)),  // v_swap_b32 v5, v3
    ] {
        let _ = op;
        let mut words = vec![
            0x7E0C_02F2, // v_mov_b32 v6, 1.0
            vmov(3, 10),
            smovm0(1),
            movrel,
        ];
        words.extend(exp_mrt0());
        words.push(END);
        let program = build(&words, false);
        let root = RootBlock::layout(&[], false).expect("empty root");
        match emit_fragment_root(&program, &no_io(), &root, &[]) {
            Err(ShaderError::Unsupported { what, .. }) => {
                assert_eq!(what, "movrel in fragment");
            }
            other => panic!("expected the fragment refusal, got {other:?}"),
        }
    }
}

#[test]
fn a_relative_base_past_the_vgpr_count_is_refused_at_decode() {
    let words = [smovm0(0), vop1(67, 6, 256 + 6), END];
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    match crate::ir::build(&code, false, 4) {
        Err(crate::ShaderError::Isa { reason, .. }) => {
            assert_eq!(reason, "relative VGPR base outside the program's VGPRs");
        }
        other => panic!("expected the ISA refusal, got {other:?}"),
    }
}

#[test]
fn movrel_large_vgpr_count_stays_compact_and_executes() {
    const OUT: u64 = 0x1_0000_0000;
    // 256-VGPR program doing a dynamic-M0 write followed by a dynamic-M0 read
    // in a loop-like branch under EXEC must emit O(1) SPIR-V words rather than
    // 256-entry OpSelect chains.
    let mut words = vec![
        vop1(1, 0, 128),      // v0 = 0 (store address + out-of-range fallback)
        vmov(4, 10),          // v4 = 10
        vmov(5, 20),          // v5 = 20
        vmov(1, 55),          // v1 = 55
        sop1(3, 124, 2),      // s_mov_b32 m0, s2 (dynamic index = 1 -> v5)
        vop1(66, 4, 256 + 1), // v_movreld_b32 v4, v1
        vop1(67, 2, 256 + 4), // v_movrels_b32 v2, v4
    ];
    words.extend(store(0, 2));
    words.push(END);
    let program = build_n(&words, 256);
    let module = emit_compute(&program, &no_io(), 3, [1, 1, 1]).expect("256-vgpr movrel emits");
    assert!(
        module.words.len() < 4000,
        "256-vgpr movrel blew up to {} words",
        module.words.len()
    );
    let mut mem = BTreeMap::new();
    eval_spirv(
        &module.words,
        &[OUT as u32, (OUT >> 32) as u32, 1],
        &mut mem,
    );
    assert_eq!(mem[&OUT], 55);
    let mut mem_zero = BTreeMap::new();
    eval_spirv(
        &module.words,
        &[OUT as u32, (OUT >> 32) as u32, 0],
        &mut mem_zero,
    );
    assert_eq!(mem_zero[&OUT], 55);
    let mut mem_oob = BTreeMap::new();
    eval_spirv(
        &module.words,
        &[OUT as u32, (OUT >> 32) as u32, 252],
        &mut mem_oob,
    );
    assert_eq!(mem_oob[&OUT], 0);
}

#[test]
fn movrel_in_fragment_emits_under_approximate_policy() {
    for movrel in [
        vop1(66, 5, 256 + 3),  // v_movreld_b32 v5, v3
        vop1(67, 6, 256 + 5),  // v_movrels_b32 v6, v5
        vop1(101, 5, 256 + 3), // v_swap_b32 v5, v3
    ] {
        let mut words = vec![
            0x7E0C_02F2, // v_mov_b32 v6, 1.0
            vmov(3, 10),
            vmov(5, 20),
            smovm0(0),
            movrel,
        ];
        words.extend(exp_mrt0());
        words.push(END);
        let program = build(&words, false);
        let root = RootBlock::layout(&[], false).expect("empty root");
        emit_fragment_root_with_options(
            &program,
            &no_io(),
            &root,
            &[],
            &ParamWidths::default(),
            EmitOptions::default().with_helper_lane_policy(HelperLanePolicy::Approximate),
        )
        .expect("Approximate helper-lane policy must allow movrel in fragment");
    }
}
