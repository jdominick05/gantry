//! Random programs against `EmitOptions::with_root_view_limits`: whatever a
//! program does to the address of a root view, a load reads nothing outside
//! the views or is counted as unbounded. Fixed seeds.

use super::root_view_limits::{PHYS_READS, lane_io};
use super::*;
use crate::spirv::{RootBlock, RootShape, SgprBinding};
use std::collections::BTreeMap;

const OUT: u64 = 0x0000_0007_0000_0000;
const LANES: usize = 32;
/// The view bases to draw from; the last one ends with the address space.
const BASES: [u64; 4] = [
    0x0000_0003_0001_0000,
    0x0000_0005_0002_0000,
    0xFFFF_8000_0001_0000,
    0u64.wrapping_sub(128),
];
/// The address pairs a program computes with: `s[4:5]`, `s[6:7]`, `s[8:9]`, `s[12:13]`.
const PAIRS: [u32; 4] = [4, 6, 8, 12];
const VCC_LO: u32 = 106;
const M0: u32 = 124;
const COUNTER: u32 = 24;

struct Rng(u64);

impl Rng {
    fn below(&mut self, bound: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % bound
    }

    fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len() as u64) as usize]
    }
}

fn sop2(op: u32, dst: u32, a: u32, b: u32) -> u32 {
    0x8000_0000 | (op << 23) | (dst << 16) | (b << 8) | a
}

fn sop1(op: u32, dst: u32, src: u32) -> u32 {
    0xBE80_0000 | (dst << 16) | (op << 8) | src
}

/// `op dst, a, value` with the value inline where it can be.
fn sop2_const(words: &mut Vec<u32>, op: u32, dst: u32, a: u32, value: i32) {
    match value {
        0..=64 => words.push(sop2(op, dst, a, 128 + value as u32)),
        -16..=-1 => words.push(sop2(op, dst, a, 192 + (-value) as u32)),
        _ => words.extend([sop2(op, dst, a, 255), value as u32]),
    }
}

/// `s[dst] = s[src]` by way of the lanes: v_mov_b32 v11, s; a DS shuffle from
/// v11 to v13; v_readfirstlane_b32 s, v13.
fn shuffle(rng: &mut Rng, words: &mut Vec<u32>, dst: u32, src: u32) {
    words.push(0x7E00_0200 | (11 << 17) | src);
    if rng.below(2) == 0 {
        // ds_swizzle_b32 v13, v11, every lane its own.
        words.extend([0xD800_0000 | (0x35 << 18) | 0x1F, (13 << 24) | 11]);
    } else {
        // v_mov_b32 v10, 0; ds_bpermute_b32 v13, v10, v11
        words.push(0x7E00_0200 | (10 << 17) | 128);
        words.extend([0xD800_0000 | (0xB3 << 18), (13 << 24) | (11 << 8) | 10]);
    }
    words.push(0x7E00_0400 | (dst << 17) | (256 + 13));
}

/// What a program may do with addresses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    /// Every value stays the address of one view or a small distance into it.
    Clean,
    /// Whole addresses of two views: copies, small offsets, sums and the distances between them.
    Mixed,
    /// Also halves, crossed halves and arithmetic that gives no address at all.
    Anything,
}

/// One step that computes with addresses.
fn step(rng: &mut Rng, words: &mut Vec<u32>, mode: Mode) {
    let clean = mode != Mode::Anything;
    let dst = rng.pick(&PAIRS);
    let a = rng.pick(&PAIRS);
    let b = rng.pick(&PAIRS);
    let half = rng.below(2) as u32;
    let other = if clean { half } else { rng.below(2) as u32 };
    let kind = match mode {
        Mode::Clean => rng.below(7),
        Mode::Mixed => rng.pick(&[0, 0, 2, 3, 12, 12, 13]),
        Mode::Anything => rng.below(14),
    };
    match kind {
        // s_mov_b64, and one dword of it.
        0 => words.push(sop1(4, dst, a)),
        1 => words.push(sop1(3, dst + half, a + other)),
        // s_add_u32 + s_addc_u32 of a constant.
        2 => {
            let add = if clean {
                rng.pick(&[0, 4, 16, 64])
            } else {
                rng.pick(&[0, 4, 64, 260, 4096, -4, -64, -4096])
            };
            sop2_const(words, 0, dst, a, add);
            sop2_const(words, 4, dst + 1, a + 1, if add < 0 { -1 } else { 0 });
        }
        // Flags above the address.
        3 => {
            let (op, mask) = rng.pick(&[(16, 0x0004_0000), (14, 0x0000_FFFF), (16, 0x3FFF_0000)]);
            sop2_const(words, op, dst + 1, a + 1, mask);
        }
        // Through vcc, m0 or a VGPR and back.
        4 => {
            let via = rng.pick(&[VCC_LO, M0]);
            words.push(sop1(3, via, a + other));
            words.push(sop1(3, dst + half, via));
        }
        // v_mov_b32 v11, s; v_readfirstlane_b32 s, v11
        5 => {
            words.push(0x7E00_0200 | (11 << 17) | (a + other));
            words.push(0x7E00_0400 | ((dst + half) << 17) | (256 + 11));
        }
        // v_writelane_b32 v12, s, 0; v_readlane_b32 s, v12, 0
        6 => {
            words.extend([0xD761_000C, (a + other) | (128 << 9)]);
            words.extend([0xD760_0000 | (dst + half), (256 + 12) | (128 << 9)]);
        }
        // s_cselect_b32 by a comparison of a constant.
        7 => {
            words.push(0xBF06_0000 | ((128 + rng.below(2) as u32) << 8) | 128);
            words.push(sop2(10, dst + half, a + other, b + half));
        }
        // A sum of two addresses.
        8 => words.push(sop2(0, dst, a, b)),
        // s_add_u32 without its carry.
        9 => sop2_const(words, 0, dst, a, rng.pick(&[4, 260, -64])),
        // Bits inside the address.
        10 => {
            let mask = rng.pick(&[0x1, 0x8000, 0x10]);
            sop2_const(words, rng.pick(&[14, 16]), dst + half, a + other, mask);
        }
        // An address moved by the distance between two others, which is often the way to another
        // view: s_sub_u32/s_subb_u32 s[14:15], b, c; s_add_u32/s_addc_u32 dst, a or c, s[14:15].
        12 => {
            let c = rng.pick(&PAIRS);
            let from = rng.pick(&[a, c]);
            words.extend([sop2(1, 14, b, c), sop2(5, 15, b + 1, c + 1)]);
            if rng.below(3) == 0 {
                shuffle(rng, words, 14, 14);
                shuffle(rng, words, 15, 15);
            }
            words.extend([sop2(0, dst, from, 14), sop2(4, dst + 1, from + 1, 15)]);
        }
        13 => shuffle(rng, words, dst + half, a + other),
        // s_bitset0_b32 / s_bitset1_b32.
        _ => words.push(sop1(
            rng.pick(&[0x1B, 0x1D]),
            dst + half,
            128 + rng.pick(&[2, 15, 16, 31]),
        )),
    }
}

/// A few steps, plain or under a condition.
fn steps(rng: &mut Rng, words: &mut Vec<u32>, mode: Mode) {
    for _ in 0..rng.below(4) {
        if rng.below(4) == 0 {
            // s_cmp_eq_u32 0 or 1, 0; s_cbranch_scc1 over the step.
            let mut inner = Vec::new();
            step(rng, &mut inner, mode);
            words.push(0xBF06_0000 | (128 << 8) | (128 + rng.below(2) as u32));
            words.push(0xBF85_0000 | inner.len() as u32);
            words.extend(inner);
        } else {
            step(rng, words, mode);
        }
    }
}

/// The load through the V# `{s8, s9, all ones, 32_UINT}`, and a store of what
/// it read.
fn load(rng: &mut Rng, words: &mut Vec<u32>) {
    words.extend([0xBE8A_03C1, 0xBE8B_03FF, 0xFAC | (20 << 12)]);
    let null = u32::from(crate::gfx10::NULL) << 24;
    let rsrc = (8 / 4) << 16;
    match rng.below(6) {
        // s_buffer_load_dword s16, s[8:11], imm; v_mov_b32 v4, s16
        0 => words.extend([
            0xF420_0000 | (16 << 6) | 4,
            0xFA00_0000 | rng.pick(&[0, 4, 20, 23, 64, 260]),
            0x7E08_0210,
        ]),
        // buffer_load_dword / dwordx4 v4, v1, s[8:11] offen
        1 => words.extend([
            0xE000_0000 | (0x0C << 18) | (1 << 12),
            null | rsrc | (4 << 8) | 1,
        ]),
        2 => words.extend([
            0xE000_0000 | (0x0E << 18) | (1 << 12),
            null | rsrc | (4 << 8) | 1,
        ]),
        // s_or_b32 s9, s9, stride 16; buffer_load_dword v4, v0, s[8:11] idxen offset:12, and
        // dwordx4 v4, v0:v1 idxen offen offset:4
        3 => words.extend([
            0x8809_FF09,
            0x0010_0000,
            0xE000_0000 | (0x0C << 18) | (1 << 13) | 12,
            null | rsrc | (4 << 8),
        ]),
        4 => words.extend([
            0x8809_FF09,
            0x0010_0000,
            0xE000_0000 | (0x0E << 18) | (1 << 13) | (1 << 12) | 4,
            null | rsrc | (4 << 8),
        ]),
        // buffer_load_format_x v4, v0, s[8:11] idxen
        _ => words.extend([0xE000_0000 | (1 << 13), null | rsrc | (4 << 8)]),
    }
    words.extend([0xDC70_8000, (4 << 8) | 30]);
}

/// A program of address steps, a counted loop and one load. With
/// `entry_loop` the loop is the whole program and its header block 0.
fn program(rng: &mut Rng, mode: Mode, entry_loop: bool) -> Program {
    let mut words = vec![
        0x3400_0000 | (30 << 17) | (128 + 9),
        0x3400_0000 | (1 << 17) | (128 + 2),
    ];
    let mut body = Vec::new();
    steps(rng, &mut body, mode);
    let load_in_loop = entry_loop || rng.below(2) == 0;
    if load_in_loop {
        load(rng, &mut body);
    }
    steps(rng, &mut body, mode);
    // s_add_u32 s24, s24, 1; s_cmp_lt_u32 s24, n; s_cbranch_scc1 back.
    body.push(sop2(0, COUNTER, COUNTER, 129));
    body.push(0xBF0A_0000 | ((128 + 1 + rng.below(3) as u32) << 8) | COUNTER);
    body.push(0xBF85_0000 | u32::from((-(body.len() as i16) - 1) as u16));
    if entry_loop {
        // The two shifts and `s_mov_b32 s24, 0` come first, so that the
        // loop header is no branch target at offset 0.
        words.push(sop1(3, COUNTER, 128));
        words.extend(body);
        words.push(0xBF81_0000);
        return without_first_block(build(&words, false));
    }
    let before = rng.below(3);
    for _ in 0..before {
        steps(rng, &mut words, mode);
    }
    words.push(sop1(3, COUNTER, 128));
    words.extend(body);
    steps(rng, &mut words, mode);
    if !load_in_loop {
        load(rng, &mut words);
    }
    words.push(0xBF81_0000);
    build(&words, false)
}

/// The program with its first block, which only sets up the shifts and the
/// counter, turned into the state on entry, so that the loop header is block 0.
pub(super) fn without_first_block(mut program: Program) -> Program {
    let first = program.blocks.remove(0);
    assert_eq!(first.insts.len(), 3, "two shifts and the counter");
    // The shifted lane is computed again in the header, and the counter comes
    // from the root.
    let shifts: Vec<_> = first.insts[..2].to_vec();
    let counter = first.insts[2].writes[0];
    for block in &mut program.blocks {
        for pred in &mut block.preds {
            if *pred != 0 {
                *pred -= 1;
            }
        }
        match &mut block.exit {
            Exit::Jump(to) => *to -= 1,
            Exit::Branch { taken, not_taken } => {
                *taken -= 1;
                *not_taken -= 1;
            }
            _ => {}
        }
    }
    let header = &mut program.blocks[0];
    let from_first = header.preds.iter().position(|&p| p == 0);
    assert_eq!(from_first, Some(0), "the entry edge is the first");
    header.preds.remove(0);
    for phi in &mut header.phis {
        phi.args.remove(0);
    }
    header.insts.splice(0..0, shifts);
    program.inputs.push(counter);
    program
}

struct View {
    base: u64,
    size: u32,
}

impl View {
    fn holds(&self, address: u64) -> bool {
        // Every byte of the dword read.
        address >= self.base && address - self.base + 4 <= u64::from(self.size)
    }
}

/// The output memory and every address read.
fn run(module: &SpirvModule, views: &[View; 2]) -> (BTreeMap<u64, u32>, Vec<u64>) {
    let mut push = vec![OUT as u32, (OUT >> 32) as u32];
    for view in views {
        push.extend([
            view.base as u32,
            (view.base >> 32) as u32 & 0xFFFF,
            view.size,
            0,
        ]);
    }
    push.push(0);
    let mut memory: BTreeMap<u64, u32> = views
        .iter()
        .flat_map(|view| {
            (0..3000u64).map(move |i| view.base.wrapping_add((4 * i).wrapping_sub(4096)))
        })
        .map(|address| (address, address as u32 | 1))
        .collect();
    PHYS_READS.with(|reads| reads.borrow_mut().clear());
    eval_spirv_wave(&module.words, &push, LANES, &mut memory);
    let out = memory
        .range(OUT..OUT + 512 * LANES as u64)
        .map(|(&a, &w)| (a, w))
        .collect();
    (out, PHYS_READS.with(|reads| reads.borrow().clone()))
}

/// Emits one program with and without limits and runs both, or says which
/// read got past them.
fn check(seed: u64, mode: Mode) -> Result<(usize, usize), String> {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let entry_loop = rng.below(4) == 0;
    let program = program(&mut rng, mode, entry_loop);
    let block = RootBlock::layout(
        &[
            RootShape::Constants(2),
            RootShape::Descriptor,
            RootShape::Descriptor,
            RootShape::Constants(1),
        ],
        false,
    )
    .expect("layout");
    let view = |field| move |dword| SgprBinding::Descriptor { field, dword };
    let mut bindings = vec![
        (0, SgprBinding::Constant { field: 0, dword: 0 }),
        (1, SgprBinding::Constant { field: 0, dword: 1 }),
        (COUNTER as u8, SgprBinding::Constant { field: 3, dword: 0 }),
    ];
    // A clean program sees one view only, in every pair.
    let second = if mode == Mode::Clean { 1 } else { 2 };
    for (pair, field) in PAIRS.iter().zip([1, second, 1, second]) {
        bindings.push((*pair as u8, view(field)(0)));
        bindings.push((*pair as u8 + 1, view(field)(1)));
    }
    let module = |options| {
        emit_compute_root_with(
            &program,
            &lane_io(&program),
            &block,
            &bindings,
            [LANES as u32, 1, 1],
            0,
            options,
        )
        .map_err(|error| format!("seed {seed}: emit: {error:?}"))
    };
    let unlimited = module(EmitOptions::default())?;
    let limited = module(EmitOptions::default().with_root_view_limits())?;
    let counts = crate::spirv::root_view_load_counts(&program, &bindings);
    let bases = match mode {
        Mode::Clean => [rng.pick(&BASES[..3]), BASES[1]],
        Mode::Mixed => [BASES[0], BASES[1]],
        Mode::Anything => [rng.pick(&BASES), rng.pick(&BASES)],
    };
    let size = |rng: &mut Rng| match mode {
        Mode::Anything => rng.pick(&[0, 3, 24, 64, 130, 300, 1024, u32::MAX]),
        _ => 1 << 20,
    };
    let views = bases.map(|base| View {
        base,
        size: size(&mut rng),
    });
    let (got, reads) = run(&limited, &views);
    let outside = |reads: &[u64]| {
        reads
            .iter()
            .copied()
            .find(|&address| !views.iter().any(|view| view.holds(address)))
    };
    if mode == Mode::Anything {
        if counts.1 == 0
            && let Some(address) = outside(&reads)
        {
            return Err(format!(
                "seed {seed} entry_loop {entry_loop}: counts {counts:?}, read at {address:#x}, \
                 views {:#x}+{} {:#x}+{}",
                views[0].base, views[0].size, views[1].base, views[1].size
            ));
        }
    } else {
        // A load that stays inside the views without limits reads the same with them,
        // whichever view it is in.
        let (free, free_reads) = run(&unlimited, &views);
        if outside(&free_reads).is_none() && got != free {
            return Err(format!(
                "seed {seed} {mode:?}: a load inside the views changed, counts {counts:?}"
            ));
        }
    }
    Ok(counts)
}

fn sweep(mode: Mode, seeds: u64) {
    let start = std::time::Instant::now();
    let mut failed = Vec::new();
    let mut totals = (0, 0);
    for seed in 1..=seeds {
        match check(seed, mode) {
            Ok(counts) => totals = (totals.0 + counts.0, totals.1 + counts.1),
            Err(why) => failed.push(why),
        }
    }
    eprintln!(
        "{mode:?}: bounded {}, unbounded {}, failed {} in {:?}",
        totals.0,
        totals.1,
        failed.len(),
        start.elapsed()
    );
    assert!(failed.is_empty(), "{:#?}", &failed[..failed.len().min(8)]);
    assert!(
        totals.0 > seeds as usize / 10,
        "too few bounded loads to mean anything"
    );
}

#[test]
fn a_random_program_reads_outside_no_view_uncounted() {
    sweep(Mode::Anything, 600);
}

#[test]
fn a_random_load_inside_its_view_is_unchanged() {
    sweep(Mode::Clean, 200);
}

#[test]
fn a_random_address_moved_between_views_is_not_bounded_by_the_wrong_one() {
    sweep(Mode::Mixed, 600);
}
