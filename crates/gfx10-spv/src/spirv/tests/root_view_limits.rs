//! `EmitOptions::with_root_view_limits`: a descriptor that the program builds from a root view's
//! address reads nothing past the view.

use super::*;
use crate::spirv::{RootBlock, RootShape, SgprBinding};
use std::cell::RefCell;
use std::collections::BTreeMap;

thread_local! {
    /// Every address the interpreter has read on this thread since the last `clear`.
    pub(super) static PHYS_READS: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
}

/// `v0` is the lane: the thread id in the group.
fn lane_io(program: &Program) -> Io {
    let mut io = no_io();
    io.inputs = program
        .inputs
        .iter()
        .filter(|&&(reg, _)| reg == crate::ir::Reg::V(0))
        .map(|&(_, value)| (value, crate::io::Input::ThreadIdInGroup(0)))
        .collect();
    assert_eq!(io.inputs.len(), 1, "the program reads v0");
    io
}

const BUF: u64 = 0x0000_0003_0000_0000;
const OUT: u64 = 0x0000_0005_0000_0000;
const LANES: usize = 32;

fn lshl(vdst: u32, shift: u32, vsrc: u32) -> u32 {
    (0x1A << 25) | (vdst << 17) | (vsrc << 9) | (128 + shift)
}

fn mubuf(op: u32, vdata: u32, vaddr: u32, offen: bool, idxen: bool) -> [u32; 2] {
    [
        0xE000_0000 | (op << 18) | (u32::from(idxen) << 13) | (u32::from(offen) << 12),
        (u32::from(crate::gfx10::NULL) << 24) | ((8 / 4) << 16) | (vdata << 8) | vaddr,
    ]
}

/// The program's slots, per lane: how far into the view the access reaches.
const SLOT_DWORD: usize = 0;
const SLOT_X4: usize = 1;
const SLOT_SCALAR: usize = 5;
const SLOT_FORMAT: usize = 6;
const SLOTS: usize = 11;

/// Builds `V# = {view address, stride 4, all ones, 32_UINT}` in `s[8:11]` from the root view in
/// `s[4:5]` and reads through it: `v1 = 4 * lane`, `v0 = lane`.
fn program(exec: u32) -> Program {
    program_with(exec, &[])
}

/// [`program`] with `edit` run on the finished V#.
fn program_with(exec: u32, edit: &[u32]) -> Program {
    let mut words = vec![lshl(30, 9, 0), lshl(1, 2, 0)];
    words.extend([0xBE88_0304]); // s_mov_b32 s8, s4
    words.extend([0x8809_FF05, 0x0004_0000]); // s_or_b32 s9, s5, 0x40000
    words.extend([0xBE8A_03C1]); // s_mov_b32 s10, -1
    words.extend([0xBE8B_03FF, 0xFAC | (20 << 12)]); // s_mov_b32 s11, 32_UINT
    words.extend(edit);
    words.extend([0xBEFE_03FF, exec]); // s_mov_b32 exec_lo, exec
    let mut slot = 0;
    let mut keep = |words: &mut Vec<u32>, first: u32, count: u32| {
        for k in 0..count {
            words.extend([0xDC70_8000 | (4 * slot), ((first + k) << 8) | 30]);
            slot += 1;
        }
    };
    words.extend(mubuf(0x0C, 4, 1, true, false));
    keep(&mut words, 4, 1);
    words.extend(mubuf(0x0E, 4, 1, true, false));
    keep(&mut words, 4, 4);
    // s_buffer_load_dword s12, s[8:11], 20
    words.extend([0xF420_0000 | (12 << 6) | 4, 0xFA00_0000 | 20]);
    words.push(0x7E08_020C); // v_mov_b32 v4, s12
    keep(&mut words, 4, 1);
    // buffer_load_format_x by index, and tbuffer_load_format_xyzw 32_32_32_32_UINT.
    words.extend(mubuf(0, 4, 0, false, true));
    keep(&mut words, 4, 1);
    words.extend([
        0xE800_0000 | (75 << 19) | (3 << 16) | (1 << 13),
        (u32::from(crate::gfx10::NULL) << 24) | ((8 / 4) << 16) | (4 << 8),
    ]);
    keep(&mut words, 4, 4);
    assert_eq!(slot as usize, SLOTS);
    words.push(0xBF81_0000);
    build(&words, false)
}

fn memory() -> BTreeMap<u64, u32> {
    (0..4096u64)
        .map(|i| (BUF + 4 * i, 0x1000_0000 + i as u32))
        .collect()
}

fn emit(program: &Program, options: EmitOptions) -> SpirvModule {
    let block = RootBlock::layout(&[RootShape::Constants(2), RootShape::Descriptor], false)
        .expect("layout");
    let bindings = [
        (0, SgprBinding::Constant { field: 0, dword: 0 }),
        (1, SgprBinding::Constant { field: 0, dword: 1 }),
        (4, SgprBinding::Descriptor { field: 1, dword: 0 }),
        (5, SgprBinding::Descriptor { field: 1, dword: 1 }),
    ];
    emit_compute_root_with(
        program,
        &lane_io(program),
        &block,
        &bindings,
        [LANES as u32, 1, 1],
        0,
        options,
    )
    .expect("emit")
}

/// The output dwords per lane, and every address read.
fn run(module: &SpirvModule, size: u32) -> (Vec<Vec<u32>>, Vec<u64>) {
    // The interpreter fills the block member by member, so the dwords carry no padding.
    let mut push = vec![OUT as u32, (OUT >> 32) as u32];
    push.extend([BUF as u32, (BUF >> 32) as u32, size, 0]);
    PHYS_READS.with(|reads| reads.borrow_mut().clear());
    let mut memory = memory();
    eval_spirv_wave(&module.words, &push, LANES, &mut memory);
    let lanes = (0..LANES as u64)
        .map(|lane| {
            (0..SLOTS as u64)
                .map(|slot| {
                    memory
                        .get(&(OUT + 512 * lane + 4 * slot))
                        .copied()
                        .unwrap_or(u32::MAX)
                })
                .collect()
        })
        .collect();
    (lanes, PHYS_READS.with(|reads| reads.borrow().clone()))
}

#[test]
fn a_load_from_a_root_view_stops_at_the_view() {
    for exec in [u32::MAX, 0x0F0F_00FF] {
        let program = program(exec);
        let unlimited = emit(&program, EmitOptions::default());
        let limited = emit(&program, EmitOptions::default().with_root_view_limits());
        dump_module(&format!("root_view_limited_{exec:x}"), &limited.words);
        let (free, _) = run(&unlimited, 0);
        // Views that end at, one byte short of, and far past each kind of access.
        for size in [
            0, 3, 4, 15, 16, 19, 20, 23, 24, 63, 64, 65, 124, 127, 128, 140, 16384,
        ] {
            let (got, reads) = run(&limited, size);
            let end = BUF + u64::from(size);
            for &address in &reads {
                assert!(
                    (BUF..end).contains(&address) && address + 4 <= end.next_multiple_of(4),
                    "size {size} exec {exec:#x}: read at {address:#x}"
                );
            }
            for lane in 0..LANES {
                if exec >> lane & 1 == 0 {
                    continue;
                }
                let offset = 4 * lane as u32;
                let fits = |start: u32, bytes: u32| start + bytes <= size;
                let expect = |slot: usize, inside: bool| {
                    let want = if inside { free[lane][slot] } else { 0 };
                    assert_eq!(got[lane][slot], want, "size {size} lane {lane} slot {slot}");
                };
                expect(SLOT_DWORD, fits(offset, 4));
                for k in 0..4 {
                    expect(SLOT_X4 + k, fits(offset, 16));
                }
                expect(SLOT_SCALAR, fits(20, 4));
                expect(SLOT_FORMAT, fits(offset, 4));
                for k in 0..4 {
                    expect(SLOT_FORMAT + 1 + k, fits(offset, 16));
                }
            }
        }
    }
}

#[test]
fn a_descriptor_bound_whole_keeps_its_own_size() {
    // All four dwords come from the root field: its size already bounds it.
    let mut words = vec![lshl(30, 9, 0), lshl(1, 2, 0)];
    words.extend(mubuf(0x0C, 4, 1, true, false));
    words.extend([0xDC70_8000, (4 << 8) | 30, 0xBF81_0000]);
    let program = build(&words, false);
    let block = RootBlock::layout(&[RootShape::Constants(2), RootShape::Descriptor], false)
        .expect("layout");
    let bindings: Vec<(u8, SgprBinding)> = [
        (0, SgprBinding::Constant { field: 0, dword: 0 }),
        (1, SgprBinding::Constant { field: 0, dword: 1 }),
    ]
    .into_iter()
    .chain((0..4).map(|dword| (8 + dword as u8, SgprBinding::Descriptor { field: 1, dword })))
    .collect();
    let module = |options| {
        emit_compute_root_with(
            &program,
            &lane_io(&program),
            &block,
            &bindings,
            [32, 1, 1],
            0,
            options,
        )
        .expect("emit")
        .words
    };
    assert_eq!(
        module(EmitOptions::default()),
        module(EmitOptions::default().with_root_view_limits()),
    );
}

#[test]
fn root_view_loads_are_counted_as_bounded_or_not() {
    let bindings = [
        (4, SgprBinding::Descriptor { field: 1, dword: 0 }),
        (5, SgprBinding::Descriptor { field: 1, dword: 1 }),
        (6, SgprBinding::Descriptor { field: 2, dword: 0 }),
        (7, SgprBinding::Descriptor { field: 2, dword: 1 }),
    ];
    assert_eq!(
        crate::spirv::root_view_load_counts(&program(u32::MAX), &bindings),
        (5, 0)
    );
    // The low half from one view and the high half from another: a base of neither.
    let mut words = vec![0xBE88_0304, 0xBE89_0307];
    words.extend([0xBE8A_03C1, 0xBE8B_03FF, 0xFAC | (20 << 12)]);
    words.extend(mubuf(0x0C, 4, 1, true, false));
    words.push(0xBF81_0000);
    assert_eq!(
        crate::spirv::root_view_load_counts(&build(&words, false), &bindings),
        (0, 1)
    );
}

#[test]
fn a_bit_above_the_address_keeps_the_limit_and_one_inside_it_does_not() {
    // s_bitset1_b32 s9, bit: the stride and the flags start at bit 16 of the high word.
    for (bit, counts) in [(16, (1, 0)), (30, (1, 0)), (15, (0, 1))] {
        let mut words = vec![lshl(30, 9, 0), lshl(1, 2, 0)];
        words.extend([0xBE88_0304, 0xBE89_0305]); // s_mov_b32 s8, s4; s9, s5
        words.push(0xBE89_1D80 | bit); // s_bitset1_b32 s9, bit
        words.extend([0xBE8A_03C1]); // s_mov_b32 s10, -1
        words.extend([0xBE8B_03FF, 0xFAC | (20 << 12)]); // s_mov_b32 s11, 32_UINT
        words.extend(mubuf(0x0C, 4, 1, true, false));
        words.extend([0xDC70_8000, (4 << 8) | 30, 0xBF81_0000]);
        let program = build(&words, false);
        let bindings = [
            (4, SgprBinding::Descriptor { field: 1, dword: 0 }),
            (5, SgprBinding::Descriptor { field: 1, dword: 1 }),
        ];
        assert_eq!(
            crate::spirv::root_view_load_counts(&program, &bindings),
            counts,
            "bit {bit}"
        );
    }
}

#[test]
fn a_flag_bit_set_or_cleared_in_the_high_half_changes_no_bound() {
    // s_bitset1_b32 / s_bitset0_b32 s9, bit: bits 30 and 31 are flags above the 48-bit base.
    let limited = |edit: &[u32]| {
        emit(
            &program_with(u32::MAX, edit),
            EmitOptions::default().with_root_view_limits(),
        )
    };
    let plain = limited(&[]);
    for bit in [30, 31] {
        let set = 0xBE89_1D80 | bit;
        let cleared = 0xBE89_1B80 | bit;
        for edit in [&[set][..], &[cleared], &[set, cleared]] {
            let module = limited(edit);
            for size in [0, 16, 23, 64, 16384] {
                assert_eq!(
                    run(&module, size),
                    run(&plain, size),
                    "bit {bit} edit {edit:x?} size {size}"
                );
            }
        }
    }
}
