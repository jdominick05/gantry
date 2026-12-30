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
pub(super) fn lane_io(program: &Program) -> Io {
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
/// A view in the upper canonical half: its pushed high word carries only bits 47:32.
const UPPER: u64 = 0xFFFF_8000_0000_0000;
/// A view that starts 128 bytes under the end of the address space.
const TOP: u64 = 0u64.wrapping_sub(128);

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

/// Data at `base`, up to the end of the address space.
fn memory(base: u64) -> BTreeMap<u64, u32> {
    (0..4096u64)
        .filter_map(|i| Some((base.checked_add(4 * i)?, 0x1000_0000 + i as u32)))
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
    run_at(BUF, module, size)
}

/// [`run`] with the view at `base`.
fn run_at(base: u64, module: &SpirvModule, size: u32) -> (Vec<Vec<u32>>, Vec<u64>) {
    // The interpreter fills the block member by member, so the dwords carry no padding.
    let mut push = vec![OUT as u32, (OUT >> 32) as u32];
    push.extend([base as u32, (base >> 32) as u32 & 0xFFFF, size, 0]);
    PHYS_READS.with(|reads| reads.borrow_mut().clear());
    let mut memory = memory(base);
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
        // Each view with the bytes left between its base and the end of the address space.
        for (base, room) in [(BUF, u32::MAX), (UPPER, u32::MAX), (TOP, 128)] {
            let (free, _) = run_at(base, &unlimited, 0);
            // Views that end at, one byte short of, and far past each kind of access.
            for size in [
                0,
                3,
                4,
                15,
                16,
                19,
                20,
                23,
                24,
                63,
                64,
                65,
                124,
                127,
                128,
                129,
                140,
                16384,
                u32::MAX,
            ] {
                let (got, reads) = run_at(base, &limited, size);
                let bytes_in = size.min(room);
                for &address in &reads {
                    let offset = address.wrapping_sub(base);
                    assert!(
                        offset < u64::from(bytes_in)
                            && offset + 4 <= u64::from(size).next_multiple_of(4),
                        "base {base:#x} size {size} exec {exec:#x}: read at {address:#x}"
                    );
                }
                for lane in 0..LANES {
                    if exec >> lane & 1 == 0 {
                        continue;
                    }
                    let offset = 4 * lane as u32;
                    let fits = |start: u32, bytes: u32| start + bytes <= bytes_in;
                    let expect = |slot: usize, inside: bool| {
                        let want = if inside { free[lane][slot] } else { 0 };
                        assert_eq!(
                            got[lane][slot], want,
                            "base {base:#x} size {size} lane {lane} slot {slot}"
                        );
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

/// `(bounded, unbounded)` of one load through the V# at `s[srsrc..]` after `body`, with the root
/// view's first `dwords` dwords in `s[4..]`; checks that the module changes exactly when a load
/// is bounded.
fn counts(body: &[u32], srsrc: u32, dwords: u8) -> (usize, usize) {
    let mut words = vec![lshl(30, 9, 0), lshl(1, 2, 0)];
    words.extend(body);
    words.extend([
        0xE000_0000 | (0x0C << 18) | (1 << 12),
        (u32::from(crate::gfx10::NULL) << 24) | ((srsrc / 4) << 16) | (4 << 8) | 1,
    ]);
    words.extend([0xDC70_8000, (4 << 8) | 30, 0xBF81_0000]);
    let program = build(&words, false);
    let bindings: Vec<(u8, SgprBinding)> = [
        (0, SgprBinding::Constant { field: 0, dword: 0 }),
        (1, SgprBinding::Constant { field: 0, dword: 1 }),
    ]
    .into_iter()
    .chain((0..dwords).map(|dword| {
        let binding = SgprBinding::Descriptor {
            field: 1,
            dword: u32::from(dword),
        };
        (4 + dword, binding)
    }))
    .collect();
    let block = RootBlock::layout(&[RootShape::Constants(2), RootShape::Descriptor], false)
        .expect("layout");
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
        .unwrap_or_else(|error| panic!("emit {body:x?}: {error:?}"))
        .words
    };
    let counts = crate::spirv::root_view_load_counts(&program, &bindings);
    assert_eq!(
        module(EmitOptions::default()) != module(EmitOptions::default().with_root_view_limits()),
        counts.0 > 0,
        "the count and the module disagree on {body:x?}"
    );
    counts
}

#[test]
fn the_count_matches_what_is_bounded_for_edits_in_place_and_by_register() {
    // s_mov_b32 s6, -1; s_mov_b32 s7, 32_UINT: the V# is `s[4:7]` itself.
    let in_place = |edit: &[u32]| {
        let mut body = edit.to_vec();
        body.extend([0xBE86_03C1, 0xBE87_03FF, 0xFAC | (20 << 12)]);
        counts(&body, 4, 2)
    };
    assert_eq!(in_place(&[0xBE85_1D90]), (1, 0)); // s_bitset1_b32 s5, 16
    assert_eq!(in_place(&[0xBE85_1D8F]), (0, 1)); // s_bitset1_b32 s5, 15
    assert_eq!(in_place(&[0x8805_0005]), (0, 1)); // s_or_b32 s5, s5, s0

    // s_mov_b32 s8, s4; s9, s5; s10, -1; s11, 32_UINT: the V# is a copy in `s[8:11]`.
    let copy = |edit: &[u32]| {
        let mut body = vec![0xBE88_0304, 0xBE89_0305, 0xBE8A_03C1];
        body.extend([0xBE8B_03FF, 0xFAC | (20 << 12)]);
        body.extend(edit);
        counts(&body, 8, 2)
    };
    assert_eq!(copy(&[]), (1, 0));
    assert_eq!(copy(&[0xB788_0010]), (0, 1)); // s_addk_i32 s8, 16
    assert_eq!(copy(&[0xBE88_1D82]), (0, 1)); // s_bitset1_b32 s8, 2
    // s_mov_b32 s20, 30; s_bitset1_b32 s9, s20
    assert_eq!(copy(&[0xBE94_039E, 0xBE89_1D14]), (1, 0));
    // s_mov_b32 s20, 0x40000; s_or_b32 s9, s5, s20
    assert_eq!(copy(&[0xBE94_03FF, 0x0004_0000, 0x8809_1405]), (1, 0));

    // A descriptor bound whole keeps its own size; a new stride in it no longer counts bytes.
    assert_eq!(counts(&[], 4, 4), (0, 0));
    assert_eq!(counts(&[0xBE85_1D90], 4, 4), (1, 0));
    // s_mov_b32 s7, 32_UINT: nor does a fourth dword of the program's own.
    assert_eq!(counts(&[0xBE87_03FF, 0xFAC | (20 << 12)], 4, 4), (1, 0));
}

#[test]
fn a_scalar_load_with_an_unaligned_offset_needs_its_whole_dword_in_the_view() {
    // s_buffer_load_dword s12..s14, s[8:11], 21..23: each reads the dword at byte 20.
    let mut words = vec![lshl(30, 9, 0)];
    words.extend([0xBE88_0304, 0xBE89_0305, 0xBE8A_03C1]); // s8 = s4; s9 = s5; s10 = -1
    words.extend([0xBE8B_03FF, 0xFAC | (20 << 12)]); // s_mov_b32 s11, 32_UINT
    for (slot, immediate) in [21, 22, 23].into_iter().enumerate() {
        let data = 12 + slot as u32;
        words.extend([0xF420_0000 | (data << 6) | 4, 0xFA00_0000 | immediate]);
        words.push(0x7E08_0200 | data); // v_mov_b32 v4, s12..s14
        words.extend([0xDC70_8000 | (4 * slot as u32), (4 << 8) | 30]);
    }
    words.push(0xBF81_0000);
    let program = build(&words, false);
    let module = emit(&program, EmitOptions::default().with_root_view_limits());
    for base in [BUF, UPPER, TOP] {
        for size in [0, 21, 22, 23, 24, 25, u32::MAX] {
            let (got, _) = run_at(base, &module, size);
            let want = if size >= 24 { 0x1000_0005 } else { 0 };
            assert_eq!(got[0][..3], [want; 3], "base {base:#x} size {size}");
        }
    }
}

/// A load of `v4` through the V# `{s8, s9, all ones, 32_UINT}` at `4 * lane`, after `body`, stored
/// per lane.
fn moved_base(body: &[u32]) -> Program {
    let mut words = vec![lshl(30, 9, 0), lshl(1, 2, 0)];
    words.extend(body);
    words.extend([0xBE8A_03C1, 0xBE8B_03FF, 0xFAC | (20 << 12)]);
    words.extend(mubuf(0x0C, 4, 1, true, false));
    words.extend([0xDC70_8000, (4 << 8) | 30, 0xBF81_0000]);
    build(&words, false)
}

#[test]
fn a_base_moved_out_of_its_view_reads_nothing_there() {
    // s_add_u32 s8, s4, add; s_addc_u32 s9, s5, carry
    let moved =
        |add: i32, carry: i32| moved_base(&[0x8008_FF04, add as u32, 0x8209_FF05, carry as u32]);
    // Below the view: the lanes from 16 on are back inside it.
    for base in [BUF, TOP] {
        let module = emit(
            &moved(-64, -1),
            EmitOptions::default().with_root_view_limits(),
        );
        let (got, reads) = run_at(base, &module, 128);
        for address in reads {
            assert!(
                address.wrapping_sub(base) < 128 && address >= base,
                "base {base:#x}: read at {address:#x}"
            );
        }
        for (lane, out) in got.iter().enumerate() {
            let inside = lane >= 16 && 4 * (lane - 16) < 128;
            assert_eq!(out[0] != 0, inside, "base {base:#x} lane {lane}");
        }
    }
    // Past the end of the address space: a view that reaches to it, and past it by its size.
    let module = emit(
        &moved(260, 0),
        EmitOptions::default().with_root_view_limits(),
    );
    let (_, reads) = run_at(TOP, &module, 4096);
    assert_eq!(reads, [0u64; 0], "a read after the wrap");
    let (got, _) = run_at(BUF, &module, 4096);
    assert_eq!(got[1][0], 0x1000_0000 + 66);
}

/// `s_mov_b32 s24, 0`, then `body` as a loop of two passes, rearranged so that the loop header is
/// block 0 and `s24` comes from the root.
fn entry_loop(body: &[u32]) -> Program {
    let mut words = vec![lshl(30, 9, 0), lshl(1, 2, 0), 0xBE98_0380];
    let mut looped = body.to_vec();
    looped.extend([0x8018_8118, 0xBF0A_8218]); // s_add_u32 s24, s24, 1; s_cmp_lt_u32 s24, 2
    looped.push(0xBF85_0000 | u32::from((-(looped.len() as i16) - 1) as u16));
    words.extend(looped);
    words.push(0xBF81_0000);
    super::root_view_random::without_first_block(build(&words, false))
}

#[test]
fn a_loop_at_the_start_of_a_program_keeps_the_value_on_entry() {
    let load = |srsrc: u32| {
        [
            0xE000_0000 | (0x0C << 18) | (1 << 12),
            (u32::from(crate::gfx10::NULL) << 24) | ((srsrc / 4) << 16) | (4 << 8) | 1,
            0xDC70_8000,
            (4 << 8) | 30,
        ]
    };
    let view = |sgpr, field, dword| (sgpr, SgprBinding::Descriptor { field, dword });
    // The first pass loads through what `s[8:9]` holds on entry, which is no view; the second
    // through the view. No one view bounds that load.
    let mut body = vec![0xBE8A_03C1, 0xBE8B_03FF, 0xFAC | (20 << 12)];
    body.extend(load(8));
    body.extend([0xBE88_0304, 0xBE89_0305]); // s_mov_b32 s8, s4; s9, s5
    let bindings = [
        view(4, 1, 0),
        view(5, 1, 1),
        (8, SgprBinding::Constant { field: 0, dword: 0 }),
        (9, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    assert_eq!(
        crate::spirv::root_view_load_counts(&entry_loop(&body), &bindings),
        (0, 1)
    );
    // `s[4:5]` is a view on entry and moves on inside the loop: bounded.
    let mut body = vec![0xBE86_03C1, 0xBE87_03FF, 0xFAC | (20 << 12)];
    body.extend(load(4));
    body.extend([0x8004_C004, 0x8205_8005]); // s_add_u32 s4, s4, 64; s_addc_u32 s5, s5, 0
    assert_eq!(
        crate::spirv::root_view_load_counts(&entry_loop(&body), &bindings),
        (1, 0)
    );
}

/// `body` and then `s_mov_b32 s10, -1; s_mov_b32 s11, 32_UINT`.
fn sized(mut body: Vec<u32>) -> Vec<u32> {
    body.extend([0xBE8A_03C1, 0xBE8B_03FF, 0xFAC | (20 << 12)]);
    body
}

#[test]
fn an_address_is_counted_whatever_way_it_takes() {
    // Each builds the base of `s[8:9]` from the root view in `s[4:5]` in a way that no limit
    // follows.
    let high = 0xBE89_0305; // s_mov_b32 s9, s5
    for body in [
        // Through vcc_lo and m0.
        vec![0xBEEA_0304, 0xBE88_036A, high],
        vec![0xBEFC_0304, 0xBE88_037C, high],
        // v_mov_b32 v11, s4; v_readfirstlane_b32 s8, v11
        vec![0x7E16_0204, 0x7E10_050B, high],
        // The high dword as the low one, and only the high dword.
        vec![0xBE88_0305, high],
        vec![0xBE88_03C0, high],
        // Both views added: s_add_u32 s8, s4, s4.
        vec![0x8008_0404, high],
        // v_lshrrev_b64 v[10:11], 0, s[4:5]; v_readfirstlane_b32 s8, v10
        vec![0xD700_000A, 0x0880, 0x7E10_050A, high],
    ] {
        assert_eq!(counts(&sized(body), 8, 2), (0, 1));
    }
}

#[test]
fn a_long_chain_of_sums_is_analyzed_in_one_pass_each() {
    // s_mov_b32 s8, s0, then 64 times s_add_u32 s8, s8, s8: two ways into every sum.
    let mut body = vec![0xBE88_0300];
    body.extend([0x8008_0808; 64]);
    body.push(0xBE89_0305);
    assert_eq!(counts(&sized(body), 8, 2), (0, 1));
}

#[test]
fn a_sum_of_two_views_in_a_loop_is_analyzed_to_an_end() {
    // s_mov_b32 s12, s4; s24 = 0; loop { s_add_u32 s4, s4, s12 }: the sum is of the view while
    // the phi is not, and the phi is not while the sum is of none.
    let mut body = vec![0xBE8C_0304, 0xBE98_0380, 0x8004_0C04];
    body.extend([0x8018_8118, 0xBF0A_8218, 0xBF85_FFFC]);
    // s_mov_b32 s6, -1; s_mov_b32 s7, 32_UINT
    body.extend([0xBE86_03C1, 0xBE87_03FF, 0xFAC | (20 << 12)]);
    assert_eq!(counts(&body, 4, 2), (0, 1));
}

#[test]
fn a_typed_load_that_no_view_bounds_reads_up_to_the_last_byte() {
    // buffer_load_format_x by index through a root descriptor bound whole, beside one through a
    // V# built from a view.
    let mut words = vec![lshl(30, 9, 0), lshl(1, 2, 0)];
    words.extend([0xBE88_0304, 0xBE89_0305, 0xBE8A_03C1]); // s8 = s4; s9 = s5; s10 = -1
    words.extend([0xBE8B_03FF, 0xFAC | (20 << 12)]); // s_mov_b32 s11, 32_UINT
    for (slot, srsrc) in [(0, 8), (1, 12)] {
        words.extend([
            0xE000_0000 | (1 << 13),
            (u32::from(crate::gfx10::NULL) << 24) | ((srsrc / 4) << 16) | (4 << 8),
        ]);
        words.extend([0xDC70_8000 | (4 * slot), (4 << 8) | 30]);
    }
    words.push(0xBF81_0000);
    let program = build(&words, false);
    let block = RootBlock::layout(
        &[
            RootShape::Constants(2),
            RootShape::Descriptor,
            RootShape::Descriptor,
        ],
        false,
    )
    .expect("layout");
    let view = |field, dword| SgprBinding::Descriptor { field, dword };
    let mut bindings = vec![
        (0, SgprBinding::Constant { field: 0, dword: 0 }),
        (1, SgprBinding::Constant { field: 0, dword: 1 }),
        (4, view(1, 0)),
        (5, view(1, 1)),
    ];
    bindings.extend((0..4).map(|dword| (12 + dword as u8, view(2, dword))));
    let module = emit_compute_root_with(
        &program,
        &lane_io(&program),
        &block,
        &bindings,
        [LANES as u32, 1, 1],
        0,
        EmitOptions::default().with_root_view_limits(),
    )
    .expect("emit");
    // 32 records of 4 bytes that end with the address space.
    let mut push = vec![OUT as u32, (OUT >> 32) as u32];
    push.extend([BUF as u32, (BUF >> 32) as u32, 4, 0]);
    push.extend([TOP as u32, 0x0004_FFFF, LANES as u32, 0xFAC | (20 << 12)]);
    let mut memory = memory(BUF);
    memory.extend(self::memory(TOP));
    eval_spirv_wave(&module.words, &push, LANES, &mut memory);
    for lane in 0..LANES as u64 {
        assert_eq!(
            memory.get(&(OUT + 512 * lane + 4)),
            Some(&(0x1000_0000 + lane as u32)),
            "lane {lane}"
        );
    }
}

#[test]
fn a_distance_between_views_is_no_offset() {
    let bindings = [
        (4, SgprBinding::Descriptor { field: 1, dword: 0 }),
        (5, SgprBinding::Descriptor { field: 1, dword: 1 }),
        (6, SgprBinding::Descriptor { field: 2, dword: 0 }),
        (7, SgprBinding::Descriptor { field: 2, dword: 1 }),
    ];
    // s_sub_u32 s12, s6, s4; s_subb_u32 s13, s7, s5: from the first view to the second.
    let mut words = vec![0x808C_0406, 0x828D_0507];
    // s_add_u32 s8, s4, s12; s_addc_u32 s9, s5, s13: the second view's address.
    words.extend([0x8008_0C04, 0x8209_0D05]);
    words.extend([0xBE8A_03C1, 0xBE8B_03FF, 0xFAC | (20 << 12)]);
    words.extend(mubuf(0x0C, 4, 1, true, false));
    words.push(0xBF81_0000);
    let count =
        |words: &[u32]| crate::spirv::root_view_load_counts(&build(words, false), &bindings);
    assert_eq!(count(&words), (0, 1));
    // v_mov_b32 v11, src; a DS shuffle from v11 to v13; v_readfirstlane_b32 s, v13.
    let swizzle = |dst: u32, src: u32| {
        [
            0x7E16_0200 | src,
            0xD800_0000 | (0x35 << 18) | 0x1F,
            (13 << 24) | 11,
            0x7E00_050D | (dst << 17),
        ]
    };
    let bpermute = |dst: u32, src: u32| {
        [
            0x7E16_0200 | src,
            0x7E14_0280,
            0xD800_0000 | (0xB3 << 18),
            (13 << 24) | (11 << 8) | 10,
            0x7E00_050D | (dst << 17),
        ]
    };
    // The distance by way of the lanes.
    let mut through = words.clone();
    through.splice(2..2, swizzle(12, 12).into_iter().chain(bpermute(13, 13)));
    assert_eq!(count(&through), (0, 1));
    // An address by way of the lanes is still counted, and no view bounds it.
    let mut moved: Vec<u32> = swizzle(8, 4).into_iter().chain(bpermute(9, 5)).collect();
    moved.extend([0xBE8A_03C1, 0xBE8B_03FF, 0xFAC | (20 << 12)]);
    moved.extend(mubuf(0x0C, 4, 1, true, false));
    moved.push(0xBF81_0000);
    assert_eq!(count(&moved), (0, 1));
}
