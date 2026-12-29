//! The dead-phi pass: what it removes, and that a module computes the same
//! with and without it on the lanes a program writes and on those it leaves.

use super::*;
use crate::spirv::prune::{KEEP_DEAD_PHIS, dead_phis};
use std::collections::BTreeMap;

const OP_NAME: u32 = 5;
const OP_CONSTANT: u32 = 43;
const OP_STORE: u32 = 62;
const OP_DECORATE: u32 = 71;
const OP_PHI: u32 = 245;

fn module(instructions: &[(u32, &[u32])]) -> Vec<u32> {
    let mut words = vec![0x0723_0203, 0x0001_0600, 0, 100, 0];
    for &(op, operands) in instructions {
        words.push((operands.len() as u32 + 1) << 16 | op);
        words.extend_from_slice(operands);
    }
    words
}

#[test]
fn only_phis_that_reach_another_instruction_are_kept() {
    // 10 is stored; 11 reaches it through 10. 20 and 21 only feed each
    // other. 30 is unused, and a constant's literal that equals its id is
    // not a use.
    let kept: [(u32, &[u32]); 4] = [
        (OP_CONSTANT, &[1, 2, 30]),
        (OP_PHI, &[1, 10, 11, 3, 2, 4]),
        (OP_PHI, &[1, 11, 2, 3, 2, 4]),
        (OP_STORE, &[5, 10]),
    ];
    let mut all = vec![
        (OP_NAME, &[20, 0][..]),
        (OP_DECORATE, &[30, 0][..]),
        kept[0],
        kept[1],
        (OP_PHI, &[1, 20, 21, 3, 2, 4][..]),
        kept[2],
        (OP_PHI, &[1, 21, 20, 3, 2, 4][..]),
        (OP_PHI, &[1, 30, 10, 3, 2, 4][..]),
        kept[3],
    ];
    assert_eq!(dead_phis(module(&all)), module(&kept));
    // Nothing dead: the words come back as they were.
    all = kept.to_vec();
    assert_eq!(dead_phis(module(&all)), module(&kept));
}

const fn sop1(op: u32, sdst: u32, ssrc: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc
}

const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0
}

/// A counted loop around two nested `s_cbranch_execz` regions. `v3` and `v5`
/// are read after the loop; `v4` and `v7` are written inside and never read,
/// so the phis that carry them are dead.
fn nested_loop(wave64: bool) -> Vec<u32> {
    let (mov, saveexec) = if wave64 { (0x04, 0x24) } else { (0x03, 0x3C) };
    let zero = |vdst| vop1(0x01, vdst, 128);
    let mut w = vec![0xBE88_0380]; // s_mov_b32 s8, 0
    w.extend([zero(3), zero(4), zero(5), zero(7)]);
    let header = w.len();
    // A merged scalar that only an unread register copies: its phi is dead.
    w.push(0xBE94_0387); // s_mov_b32 s20, 7
    w.push(vopc(0xC4, 130, 0)); // vcc = 2 > v0
    w.push(sop1(saveexec, 16, 106));
    w.push(0xBF88_0001);
    w.push(0xBE94_0389); // s_mov_b32 s20, 9
    w.push(sop1(mov, 126, 16));
    w.push(vop1(0x01, 8, 20)); // v8 = s20, unread
    w.push(sop2(0x00, 9, 8, 130)); // s9 = s8 + 2
    w.push(vopc(0xC4, 9, 0)); // vcc = s9 > v0
    w.push(sop1(saveexec, 12, 106));
    let outer = w.len();
    w.push(0xBF88_0000);
    w.push(vop2(0x25, 3, 256, 3)); // v3 += v0
    w.push(vop2(0x25, 4, 129, 4)); // v4 += 1, dead
    w.push(vop2(0x1B, 6, 129, 0)); // v6 = v0 & 1
    w.push(vopc(0xC2, 129, 6)); // vcc = v6 == 1
    w.push(sop1(saveexec, 14, 106));
    let inner = w.len();
    w.push(0xBF88_0000);
    w.push(vop2(0x25, 5, 129, 5)); // v5 += 1
    w.push(vop2(0x25, 7, 256 + 5, 7)); // v7 += v5, dead
    w[inner] |= (w.len() - inner - 1) as u32;
    w.push(sop1(mov, 126, 14));
    w[outer] |= (w.len() - outer - 1) as u32;
    w.push(sop1(mov, 126, 12));
    w.push(sop2(0x00, 8, 8, 129)); // s8 += 1
    w.push(0xBF0A_0000 | (131 << 8) | 8); // s_cmp_lt_u32 s8, 3
    let back = (header as i32 - w.len() as i32 - 1) as u16;
    w.push(0xBF85_0000 | u32::from(back)); // s_cbranch_scc1 header
    w.push(vop2(0x1A, 9, 131, 0)); // v9 = v0 * 8
    w.extend([0xDC70_8000, (3 << 8) | 9, 0xDC70_8004, (5 << 8) | 9]);
    w.push(0xBF81_0000);
    w
}

#[test]
fn a_loop_with_nested_regions_computes_the_same_without_its_dead_phis() {
    const OUT: u64 = 0x0000_0004_0000_6000;
    let phis = |words: &[u32]| {
        instructions(words)
            .iter()
            .filter(|(op, _)| *op == OP_PHI)
            .count()
    };
    for wave64 in [false, true] {
        let width = if wave64 { 64u32 } else { 32 };
        let program = build(&nested_loop(wave64), wave64);
        let emit =
            || emit_compute(&program, &thread_id_io(&program), 2, [width, 1, 1]).expect("emit");
        let pruned = emit();
        KEEP_DEAD_PHIS.set(true);
        let unpruned = emit();
        KEEP_DEAD_PHIS.set(false);
        assert!(
            phis(&pruned.words) < phis(&unpruned.words),
            "wave64={wave64}: {} phis of {}",
            phis(&pruned.words),
            phis(&unpruned.words)
        );
        let name = format!("dead_phi_nested_loop_wave{width}");
        validate_vulkan_spirv(&name, &pruned.words);
        let push = [OUT as u32, (OUT >> 32) as u32];
        let run = |words: &[u32]| {
            let mut mem = BTreeMap::new();
            eval_spirv_wave(words, &push, width as usize, &mut mem);
            mem
        };
        let mem = run(&pruned.words);
        assert_eq!(mem, run(&unpruned.words), "wave64={wave64}");
        for lane in 0..width {
            let rounds = (0..3).filter(|round| lane < round + 2).count() as u32;
            let base = OUT + 8 * u64::from(lane);
            assert_eq!(mem[&base], lane * rounds, "wave64={wave64} lane {lane}");
            assert_eq!(
                mem[&(base + 4)],
                if lane % 2 == 1 { rounds } else { 0 },
                "wave64={wave64} lane {lane}"
            );
        }
    }
}
