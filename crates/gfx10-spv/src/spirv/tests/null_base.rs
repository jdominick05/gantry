//! Accesses through a base address of 0, executed with the interpreter.
//!
//! A null root view reads as 0 in D3D12, and a host can bind one as address 0
//! with a record count that does not stop the access. The memory just above
//! address 0 is filled with a marker here: a load that reaches it returns the
//! marker, and a store or atomic that reaches it changes it.

use super::*;
use std::collections::BTreeMap;

const MARKER: u32 = 0xDEAD_BEEF;
const MARKED_END: u64 = 0x400;
const TABLE: u64 = 0x0000_0002_0000_0000;
const OUT: u64 = 0x0000_0003_0000_0000;
/// An address that fits one register, for accesses whose base pair is 0 and
/// whose register offset is the whole address.
const LOW: u64 = 0x5000_0000;
/// `R32_UINT` with the identity destination swizzle.
const WORD3: u32 = (20 << 12) | 0xFAC;
const V_ZERO: u32 = 0x7E00_0280; // v_mov_b32 v0, 0
const S_ENDPGM: u32 = 0xBF81_0000;

/// `global_store_dword v0, v<data>, s[4:5] offset:<offset>`.
fn out(data: u32, offset: u32) -> [u32; 2] {
    [0xDC70_8000 | offset, (4 << 16) | (data << 8)]
}

/// `buffer_<op> v<data>, v1, s[0:3], null offen offset:16`.
fn mubuf(op: u32, data: u32, glc: bool) -> [u32; 2] {
    [
        0xE000_0000 | (op << 18) | (u32::from(glc) << 14) | (1 << 12) | 16,
        0x7D00_0001 | (data << 8),
    ]
}

/// `tbuffer_<op> v<data>, v1, s[0:3], 32_FLOAT, null offen offset:16`.
fn mtbuf(op: u32, data: u32) -> [u32; 2] {
    [
        0xE800_0000 | (22 << 19) | (op << 16) | (1 << 12) | 16,
        0x7D00_0001 | (data << 8),
    ]
}

fn memory() -> BTreeMap<u64, u32> {
    let mut memory: BTreeMap<u64, u32> = (0..MARKED_END)
        .step_by(4)
        .map(|address| (address, MARKER))
        .collect();
    memory.extend((0..64u32).map(|i| (TABLE + u64::from(4 * i), 1000 + i)));
    memory.extend((0..8u32).map(|i| (LOW + u64::from(4 * i), 2000 + i)));
    memory
}

/// Run `words` with the buffer descriptor `s[0:3]` at `base` and the output
/// pointer `s[4:5]` at [`OUT`].
fn run(name: &str, words: &[u32], base: u64, size: u32) -> BTreeMap<u64, u32> {
    let module = emit_compute(&build(words, false), &no_io(), 6, [1, 1, 1]).expect("emit");
    dump_module(name, &module.words);
    let mut memory = memory();
    let push = [
        base as u32,
        (base >> 32) as u32,
        size,
        WORD3,
        OUT as u32,
        (OUT >> 32) as u32,
    ];
    eval_spirv(&module.words, &push, &mut memory);
    memory
}

fn assert_near_null_untouched(after: &BTreeMap<u64, u32>) {
    let before = memory();
    let written: Vec<_> = after
        .range(..0x1_0000)
        .filter(|&(address, value)| before.get(address) != Some(value))
        .collect();
    assert!(
        written.is_empty(),
        "a store or atomic reached memory near address 0: {written:X?}"
    );
}

fn outputs(memory: &BTreeMap<u64, u32>, count: u64) -> Vec<u32> {
    (0..count).map(|i| memory[&(OUT + 4 * i)]).collect()
}

#[test]
fn a_scalar_buffer_load_through_a_null_base_returns_zero() {
    let mut words = vec![V_ZERO];
    // s_buffer_load_dword s8 and s_buffer_load_dwordx4 s[12:15], offset 16.
    words.extend([0xF420_0200, 0xFA00_0010, 0xF428_0300, 0xFA00_0010]);
    for (i, sgpr) in [8u32, 12, 13, 14, 15].into_iter().enumerate() {
        words.push(0x7E02_0200 | sgpr); // v_mov_b32 v1, s<sgpr>
        words.extend(out(1, 4 * i as u32));
    }
    words.push(S_ENDPGM);

    let memory = run("null_s_buffer_load", &words, 0, u32::MAX);
    assert_eq!(outputs(&memory, 5), [0; 5]);

    let memory = run("null_s_buffer_load", &words, TABLE, 256);
    assert_eq!(outputs(&memory, 5), [1004, 1004, 1005, 1006, 1007]);
}

#[test]
fn a_buffer_load_through_a_null_base_returns_zero() {
    let mut words = vec![V_ZERO, 0x7E02_0280]; // v0 = 0 ; v1 = 0
    words.extend(mubuf(0x0C, 4, false)); // buffer_load_dword
    words.extend(mubuf(0x08, 5, false)); // buffer_load_ubyte
    words.extend(mubuf(0x00, 6, false)); // buffer_load_format_x
    words.extend(mtbuf(0, 7)); // tbuffer_load_format_x
    for (i, vgpr) in [4u32, 5, 6, 7].into_iter().enumerate() {
        words.extend(out(vgpr, 4 * i as u32));
    }
    words.push(S_ENDPGM);

    let memory = run("null_buffer_load", &words, 0, u32::MAX);
    assert_eq!(outputs(&memory, 4), [0; 4]);

    let memory = run("null_buffer_load", &words, TABLE, 256);
    assert_eq!(outputs(&memory, 4), [1004, 1004 & 0xFF, 1004, 1004]);
}

#[test]
fn a_buffer_store_or_atomic_through_a_null_base_does_nothing() {
    for (name, access) in [
        ("null_buffer_store_dword", mubuf(0x1C, 8, false)),
        ("null_buffer_store_byte", mubuf(0x18, 8, false)),
        ("null_buffer_store_format", mubuf(0x04, 8, false)),
        ("null_tbuffer_store", mtbuf(4, 8)),
        ("null_buffer_atomic", mubuf(0x32, 8, true)), // atomic_add, glc
    ] {
        // v0 = 0 ; v1 = 0 ; v8 = 7
        let mut words = vec![V_ZERO, 0x7E02_0280, 0x7E10_0287];
        words.extend(access);
        words.extend(out(8, 0));
        words.push(S_ENDPGM);
        let atomic = name == "null_buffer_atomic";

        let memory = run(name, &words, 0, u32::MAX);
        assert_near_null_untouched(&memory);
        // A returning atomic reads 0; a store leaves its data register alone.
        assert_eq!(outputs(&memory, 1), [if atomic { 0 } else { 7 }], "{name}");

        let memory = run(name, &words, TABLE, 256);
        assert_ne!(memory[&(TABLE + 16)], 1004, "{name} writes a bound buffer");
        assert_eq!(
            outputs(&memory, 1),
            [if atomic { 1004 } else { 7 }],
            "{name}"
        );
    }
}

#[test]
fn a_scalar_load_through_a_null_pointer_returns_zero() {
    // s_load_dwordx2 s[8:9], s[0:1], null offset:16
    let words = [
        V_ZERO,
        0xF404_0200,
        0xFA00_0010,
        0x7E08_0208, // v_mov_b32 v4, s8
        0x7E0A_0209, // v_mov_b32 v5, s9
        out(4, 0)[0],
        out(4, 0)[1],
        out(5, 4)[0],
        out(5, 4)[1],
        S_ENDPGM,
    ];
    let memory = run("null_s_load", &words, 0, 0);
    assert_eq!(outputs(&memory, 2), [0; 2]);

    let memory = run("null_s_load", &words, TABLE, 0);
    assert_eq!(outputs(&memory, 2), [1004, 1005]);
}

/// A `global_*` access at byte offset 16. `saddr` 0 is the pair `s[0:1]` plus
/// the offset register `addr`; 0x7D is no pair, and then `addr` names a
/// 64-bit VGPR pointer.
fn global(op: u32, addr: u32, data: u32, dst: u32, saddr: u32, glc: bool) -> [u32; 2] {
    [
        0xDC00_8010 | (op << 18) | (u32::from(glc) << 16),
        (dst << 24) | (saddr << 16) | (data << 8) | addr,
    ]
}

/// `v[2:3] = s[0:1]`, the pointer a `global_*` with no SGPR pair takes.
const V_POINTER: [u32; 2] = [0x7E04_0200, 0x7E06_0201];
const NO_SADDR: u32 = 0x7D;

#[test]
fn a_global_load_through_a_null_pointer_returns_zero() {
    let mut words = vec![V_ZERO];
    words.extend(V_POINTER);
    words.extend(global(0x0C, 2, 0, 5, NO_SADDR, false)); // global_load_dword
    words.extend(global(0x08, 2, 0, 6, NO_SADDR, false)); // global_load_ubyte
    words.extend(out(5, 0));
    words.extend(out(6, 4));
    words.push(S_ENDPGM);

    let memory = run("null_global_load", &words, 0, 0);
    assert_eq!(outputs(&memory, 2), [0; 2]);

    let memory = run("null_global_load", &words, TABLE, 0);
    assert_eq!(outputs(&memory, 2), [1004, 1004 & 0xFF]);
}

#[test]
fn a_global_store_or_atomic_through_a_null_pointer_does_nothing() {
    for (name, access) in [
        (
            "null_global_store_dword",
            global(0x1C, 2, 8, 0, NO_SADDR, false),
        ),
        (
            "null_global_store_byte",
            global(0x18, 2, 8, 0, NO_SADDR, false),
        ),
        ("null_global_atomic", global(0x32, 2, 8, 8, NO_SADDR, true)), // atomic_add
    ] {
        // v0 = 0 ; v8 = 7
        let mut words = vec![V_ZERO, 0x7E10_0287];
        words.extend(V_POINTER);
        words.extend(access);
        words.extend(out(8, 0));
        words.push(S_ENDPGM);
        let atomic = name == "null_global_atomic";

        let memory = run(name, &words, 0, 0);
        assert_near_null_untouched(&memory);
        assert_eq!(outputs(&memory, 1), [if atomic { 0 } else { 7 }], "{name}");

        let memory = run(name, &words, TABLE, 0);
        assert_ne!(
            memory[&(TABLE + 16)],
            1004,
            "{name} writes through a pointer"
        );
        assert_eq!(
            outputs(&memory, 1),
            [if atomic { 1004 } else { 7 }],
            "{name}"
        );
    }
}

#[test]
fn a_zero_pair_with_a_register_offset_still_reaches_the_address() {
    // s0:s1 = 0 ; s2 = the whole address.
    // s_load_dword s8, s[0:1], s2
    let mut words = vec![V_ZERO, 0xF400_0200, 0x0400_0000];
    words.push(0x7E08_0208); // v_mov_b32 v4, s8
    words.push(0x7E02_0202); // v_mov_b32 v1, s2
    words.extend(global(0x0C, 1, 0, 5, 0, false)); // global_load_dword
    words.push(0x7E10_0287); // v_mov_b32 v8, 7
    words.extend(global(0x1C, 1, 8, 0, 0, false)); // global_store_dword
    words.extend(out(4, 0));
    words.extend(out(5, 4));
    words.push(S_ENDPGM);

    let memory = run("zero_pair_offset", &words, 0, LOW as u32);
    assert_eq!(outputs(&memory, 2), [2000, 2004]);
    assert_eq!(memory[&(LOW + 16)], 7);
}
