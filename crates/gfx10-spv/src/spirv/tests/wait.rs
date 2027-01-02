//! Tests for coherent (`glc`/`dlc`) loads deciding wait loops.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;
use crate::io::{Input, Io};
use crate::ir::Reg;

const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT_0: u32 = 0xBF8C_0000;
const EXEC_LO: u32 = 126;
const VCC_LO: u32 = 106;
const NULL: u32 = crate::gfx10::NULL as u32;
const INLINE_0: u32 = 128;
const INLINE_1: u32 = 129;
const INLINE_NEG1: u32 = 193;

type AtomicLoadHook = Box<dyn FnMut(u64, &mut BTreeMap<u64, u32>)>;

thread_local! {
    static ATOMIC_LOAD_HOOK: RefCell<Option<AtomicLoadHook>> = RefCell::new(None);
}

pub(super) fn on_phys_atomic_load(address: u64, memory: &mut BTreeMap<u64, u32>) {
    ATOMIC_LOAD_HOOK.with(|slot| {
        if let Some(hook) = slot.borrow_mut().as_mut() {
            hook(address, memory);
        }
    });
}

struct AtomicLoadHookGuard;

impl Drop for AtomicLoadHookGuard {
    fn drop(&mut self) {
        ATOMIC_LOAD_HOOK.with(|slot| {
            *slot.borrow_mut() = None;
        });
    }
}

fn with_atomic_load_hook<F, R>(hook: F, run: impl FnOnce() -> R) -> R
where
    F: FnMut(u64, &mut BTreeMap<u64, u32>) + 'static,
{
    ATOMIC_LOAD_HOOK.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(hook));
    });
    let _guard = AtomicLoadHookGuard;
    run()
}

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
}

const fn sopc(op: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0
}

const fn sopp(op: u32, simm16: i16) -> u32 {
    0xBF80_0000 | (op << 16) | (simm16 as u16 as u32)
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

const fn vop1_sdwa(op: u32, vdst: u32, src0_vgpr: u32, dst_sel: u32, dst_unused: u32) -> [u32; 2] {
    [
        0x7E00_0000 | (vdst << 17) | (op << 9) | 0xF9,
        (6 << 16) | (dst_unused << 11) | (dst_sel << 8) | src0_vgpr,
    ]
}

const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0
}

const fn vop3(op: u32, dst: u32, src0: u32, src1: u32) -> [u32; 2] {
    [0xD400_0000 | (op << 16) | dst, (src1 << 9) | src0]
}

#[allow(clippy::too_many_arguments)]
const fn mubuf(
    op: u32,
    vdata: u32,
    vaddr: u32,
    srsrc: u32,
    soffset: u32,
    offset: u16,
    offen: bool,
    glc: bool,
    dlc: bool,
) -> [u32; 2] {
    let w0 = 0xE000_0000
        | (op << 18)
        | ((dlc as u32) << 15)
        | ((glc as u32) << 14)
        | ((offen as u32) << 12)
        | (offset as u32 & 0xFFF);
    let w1 = (soffset << 24) | ((srsrc >> 2) << 16) | (vdata << 8) | vaddr;
    [w0, w1]
}

#[allow(clippy::too_many_arguments)]
const fn global_mem(
    op: u32,
    vdst: u32,
    vaddr: u32,
    vdata: u32,
    saddr: u32,
    offset: i16,
    glc: bool,
    dlc: bool,
) -> [u32; 2] {
    let w0 = 0xDC00_8000
        | (op << 18)
        | ((glc as u32) << 16)
        | ((dlc as u32) << 12)
        | ((offset as u32) & 0xFFF);
    let w1 = (vdst << 24) | (saddr << 16) | (vdata << 8) | vaddr;
    [w0, w1]
}

const fn smem(op: u32, sdata: u32, sbase: u32, offset: u32, glc: bool, dlc: bool) -> [u32; 2] {
    let w0 = 0xF400_0000
        | (op << 18)
        | ((glc as u32) << 16)
        | ((dlc as u32) << 14)
        | (sdata << 6)
        | (sbase >> 1);
    let w1 = (NULL << 25) | (offset & 0x1F_FFFF);
    [w0, w1]
}

fn input_of(program: &Program, reg: Reg) -> Value {
    program
        .inputs
        .iter()
        .find(|(r, _)| *r == reg)
        .map(|(_, v)| *v)
        .unwrap_or_else(|| panic!("missing input {reg:?}"))
}

fn atomic_loads(words: &[u32]) -> Vec<(u32, u32)> {
    let insts = instructions(words);
    let u32_type = type_32(&insts, 21);
    insts
        .iter()
        .filter(|(op, _)| *op == OP_ATOMIC_LOAD)
        .map(|(_, a)| {
            (
                u32_constant_value(&insts, u32_type, a[3]),
                u32_constant_value(&insts, u32_type, a[4]),
            )
        })
        .collect()
}

fn emit_checked_compute(
    label: &str,
    words: &[u32],
    io: &Io,
    push_dwords: u32,
    local_size: [u32; 3],
) -> SpirvModule {
    let program = build(words, false);
    let module = emit_compute(&program, io, push_dwords, local_size)
        .unwrap_or_else(|e| panic!("{label}: emit failed: {e:?}"));
    validate_vulkan_spirv(label, &module.words);
    module
}

/// The Wave32 flag-wait loop from problem A: lanes in `exec` load the flag
/// while disabled lanes receive `1` via `v_mov_b32 v2, 1` under the inverted
/// mask, then all lanes compare against `1` and loop until either the flag
/// becomes `1` or the timeout counter reaches `0x10000`.
#[test]
fn part_a_wave32_wait_loop_emits_acquire_atomic_and_terminates_on_write() {
    let mut words = vec![
        sop1(0x03, 8, INLINE_0), // 0: s_mov_b32 s8, 0
        vop1(0x01, 2, INLINE_0), // 1: v_mov_b32 v2, 0
        // loop (word 2):
        vopc(0xC6, 12, 1),                // 2: v_cmp_ge_u32 vcc_lo, s12, v1
        sop1(0x03, EXEC_LO, VCC_LO),      // 3: s_mov_b32 exec_lo, vcc_lo
        sopp(0x08, 3),                    // 4: s_cbranch_execz skip (word 8)
        vop1(0x01, 2, INLINE_0),          // 5: v_mov_b32 v2, 0
    ];
    // 6..=7: buffer_load_dword v2, v2, s[20:23], 0 offen glc dlc
    words.extend(mubuf(0x0C, 2, 2, 20, INLINE_0, 0, true, true, true));
    // skip (word 8):
    words.extend([
        sop2(0x14, EXEC_LO, INLINE_NEG1, EXEC_LO), // 8: s_andn2_b32 exec_lo, -1, exec_lo
        vop1(0x01, 2, INLINE_1),                   // 9: v_mov_b32 v2, 1
        sop1(0x03, EXEC_LO, INLINE_NEG1),          // 10: s_mov_b32 exec_lo, -1
        S_WAITCNT_0,                               // 11: s_waitcnt vmcnt(0)
    ]);
    // 12..=13: v_cmp_ne_i32 s9, 1, v2
    words.extend(vop3(0x085, 9, INLINE_1, 256 + 2));
    words.extend([
        sop2(0x0E, 9, 9, EXEC_LO),                 // 14: s_and_b32 s9, s9, exec_lo
        sop2(0x0A, 11, INLINE_NEG1, INLINE_0),     // 15: s_cselect_b32 s11, -1, 0
        sop2(0x00, 8, 8, INLINE_1),                // 16: s_add_u32 s8, s8, 1
        sopc(0x09, 8, 0xFF),                       // 17: s_cmp_ge_u32 s8, 0x10000
        0x0001_0000,                               // 18: literal 0x10000
        sop2(0x0A, 13, INLINE_NEG1, INLINE_0),     // 19: s_cselect_b32 s13, -1, 0
        sop2(0x16, 13, 13, 11),                    // 20: s_orn2_b32 s13, s13, s11
        sopp(0x04, -20),                           // 21: s_cbranch_scc0 loop (word 2)
        // after (word 22): read data after loop and record count + data.
        vop1(0x01, 3, 8),                          // 22: v_mov_b32 v3, s8
        vop1(0x01, 4, INLINE_0 + 4),               // 23: v_mov_b32 v4, 4
    ]);
    // 24..=25: plain buffer_load_dword v5, v4, s[20:23], 0 offen
    words.extend(mubuf(0x0C, 5, 4, 20, INLINE_0, 0, true, false, false));
    words.push(vop1(0x01, 6, INLINE_0 + 8)); // 26: v_mov_b32 v6, 8
    words.extend(mubuf(0x1C, 3, 6, 20, INLINE_0, 0, true, false, false)); // 27..=28: store s8
    words.push(vop1(0x01, 6, INLINE_0 + 12)); // 29: v_mov_b32 v6, 12
    words.extend(mubuf(0x1C, 5, 6, 20, INLINE_0, 0, true, false, false)); // 30..=31: store data
    words.push(S_ENDPGM); // 32

    let program = build(&words, false);
    let wait = crate::ir::coherent_wait_loads(&program).expect("wait analysis");
    assert_eq!(wait.len(), 1, "must find the coherent wait load");
    let io = Io {
        inputs: vec![(input_of(&program, Reg::V(1)), Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute(&program, &io, 24, [32, 1, 1]).expect("emit part A");
    validate_vulkan_spirv("wait_part_a", &module.words);

    assert_eq!(
        atomic_loads(&module.words),
        vec![(SCOPE_DEVICE, MEMORY_SEMANTICS_DEVICE_ACQUIRE)],
        "wait load must emit Device Acquire|UniformMemory OpAtomicLoad"
    );
    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21);
    assert!(
        !physical_loads(&insts, u32_type).is_empty(),
        "post-loop plain data load stays a plain OpLoad"
    );

    const BASE: u64 = 0x1_0000;
    let mut push = vec![0u32; 24];
    push[12] = 1; // lanes 0 and 1 poll; lanes 2..32 skip and take v2 = 1
    push[20] = BASE as u32;
    push[21] = (BASE >> 32) as u32;
    push[22] = 64;
    push[23] = 0;

    let mut memory = BTreeMap::from([(BASE, 0u32), (BASE + 4, 0u32)]);
    let reads = Arc::new(AtomicUsize::new(0));
    let reads_hook = Arc::clone(&reads);
    with_atomic_load_hook(
        move |addr, mem| {
            if addr == BASE {
                let n = reads_hook.fetch_add(1, Ordering::Relaxed) + 1;
                // 2 active polling lanes per iteration: publish data + flag on
                // the start of iteration 3 (5th atomic read).
                if n == 5 {
                    mem.insert(BASE + 4, 0xCAFE_BABE);
                    mem.insert(BASE, 1);
                }
            }
        },
        || eval_spirv_wave(&module.words, &push, 32, &mut memory),
    );
    assert_eq!(reads.load(Ordering::Relaxed), 6);
    assert_eq!(
        memory[&(BASE + 8)],
        3,
        "loop must end on iteration 3 when the write arrives, not timeout"
    );
    assert_eq!(memory[&(BASE + 12)], 0xCAFE_BABE);
}

#[test]
fn partial_writes_of_a_emit_acquire_atomic_loads() {
    // 1. Vector write under narrowed EXEC preserves disabled lanes.
    let mut exec_words = vec![
        vop1(0x01, 1, INLINE_0),           // 0: v1 = 0
        vop1(0x01, 2, INLINE_0),           // 1: v2 = 0
        vopc(0xC2, INLINE_0, 1),           // 2 (L): v_cmp_eq_u32 vcc_lo, 0, v1
        sop1(0x03, EXEC_LO, VCC_LO),       // 3: exec_lo = vcc_lo
    ];
    exec_words.extend(mubuf(0x0C, 2, 1, 0, NULL, 0, true, true, false)); // 4..=5
    exec_words.extend([
        sop2(0x14, EXEC_LO, INLINE_NEG1, EXEC_LO), // 6: flip exec_lo
        vop1(0x01, 2, INLINE_1),                   // 7: v_mov_b32 v2, 1
        sop1(0x03, EXEC_LO, INLINE_NEG1),          // 8: restore exec_lo = -1
        vopc(0xC2, INLINE_0, 2),                   // 9: v_cmp_eq_u32 vcc_lo, 0, v2
        sopp(0x07, -9),                            // 10: s_cbranch_vccnz L (word 2)
        S_ENDPGM,
    ]);
    let m = emit_checked_compute("wait_partial_exec", &exec_words, &no_io(), 4, [32, 1, 1]);
    assert_eq!(
        atomic_loads(&m.words),
        vec![(SCOPE_DEVICE, MEMORY_SEMANTICS_DEVICE_ACQUIRE)]
    );

    // 2. SDWA with UNUSED_PRESERVE keeps old bytes; UNUSED_PAD overwrites all bits.
    let make_sdwa = |dst_unused: u32| {
        let mut w = vec![vop1(0x01, 1, INLINE_0), vop1(0x01, 2, INLINE_0)];
        w.extend(mubuf(0x0C, 2, 1, 0, NULL, 0, true, true, false)); // 2..=3
        w.extend(vop1_sdwa(0x01, 2, 1, 0, dst_unused)); // 4..=5: BYTE_0
        w.extend([vopc(0xC2, INLINE_0, 2), sopp(0x07, -6), S_ENDPGM]);
        w
    };
    let m_pres = emit_checked_compute("wait_sdwa_preserve", &make_sdwa(2), &no_io(), 4, [32, 1, 1]);
    assert_eq!(
        atomic_loads(&m_pres.words),
        vec![(SCOPE_DEVICE, MEMORY_SEMANTICS_DEVICE_ACQUIRE)]
    );
    let m_pad = emit_checked_compute("wait_sdwa_pad", &make_sdwa(0), &no_io(), 4, [32, 1, 1]);
    assert!(atomic_loads(&m_pad.words).is_empty());

    // 3. 16-bit load (`buffer_load_short_d16`) keeps the untouched upper half.
    let mut d16_words = vec![vop1(0x01, 1, INLINE_0), vop1(0x01, 2, INLINE_0)];
    d16_words.extend(mubuf(0x0C, 2, 1, 0, NULL, 0, true, true, false)); // 2..=3 (glc)
    d16_words.extend(mubuf(0x24, 2, 1, 0, NULL, 0, true, false, false)); // 4..=5 (plain d16)
    d16_words.extend([vopc(0xC2, INLINE_0, 2), sopp(0x07, -6), S_ENDPGM]);
    let m_d16 = emit_checked_compute("wait_d16_load", &d16_words, &no_io(), 4, [32, 1, 1]);
    assert!(
        atomic_loads(&m_d16.words).contains(&(SCOPE_DEVICE, MEMORY_SEMANTICS_DEVICE_ACQUIRE)),
        "coherent dword load feeding kept half of d16 load must be acquire atomic"
    );

    // 4. 16-bit VALU (`v_add_nc_u16`) keeps the upper half of its destination.
    let mut valu16_words = vec![vop1(0x01, 1, INLINE_0), vop1(0x01, 2, INLINE_0)];
    valu16_words.extend(mubuf(0x0C, 2, 1, 0, NULL, 0, true, true, false)); // 2..=3
    valu16_words.extend(vop3(0x303, 2, INLINE_1, 256 + 1)); // 4..=5: v_add_nc_u16 v2, 1, v1
    valu16_words.extend([vopc(0xC2, INLINE_0, 2), sopp(0x07, -6), S_ENDPGM]);
    let m_v16 = emit_checked_compute("wait_valu16", &valu16_words, &no_io(), 4, [32, 1, 1]);
    assert_eq!(
        atomic_loads(&m_v16.words),
        vec![(SCOPE_DEVICE, MEMORY_SEMANTICS_DEVICE_ACQUIRE)]
    );

    // 5. `v_writelane_b32` updates one lane, keeping all other lanes.
    let mut wl_words = vec![vop1(0x01, 1, INLINE_0), vop1(0x01, 2, INLINE_0)];
    wl_words.extend(mubuf(0x0C, 2, 1, 0, NULL, 0, true, true, false)); // 2..=3
    wl_words.extend(vop3(0x361, 2, 0, INLINE_0)); // 4..=5: v_writelane_b32 v2, s0, 0
    wl_words.extend([vopc(0xC2, INLINE_0, 2), sopp(0x07, -6), S_ENDPGM]);
    let m_wl = emit_checked_compute("wait_writelane", &wl_words, &no_io(), 4, [32, 1, 1]);
    assert_eq!(
        atomic_loads(&m_wl.words),
        vec![(SCOPE_DEVICE, MEMORY_SEMANTICS_DEVICE_ACQUIRE)]
    );

    // 6. `s_bitset1_b32` keeps the other 31 bits of a scalar coherent load.
    let mut bitset_words = vec![sop1(0x03, 4, INLINE_0)]; // 0: s4 = 0
    // 1..=2: s_buffer_load_dword s4, s[0:3], 0 glc
    bitset_words.extend(smem(0x08, 4, 0, 0, true, false));
    bitset_words.extend([
        sop1(0x1D, 4, INLINE_1),      // 3: s_bitset1_b32 s4, 1
        sopc(0x06, 4, INLINE_0 + 2),  // 4: s_cmp_eq_u32 s4, 2
        sopp(0x05, -5),               // 5: s_cbranch_scc1 L (word 1)
        vop1(0x01, 1, INLINE_0 + 4),  // 6: v1 = 4
        vop1(0x01, 2, 4),             // 7: v2 = s4
    ]);
    bitset_words.extend(mubuf(0x1C, 2, 1, 0, NULL, 0, true, false, false)); // 8..=9: store s4 at +4
    bitset_words.push(S_ENDPGM);
    let m_bs = emit_checked_compute("wait_bitset", &bitset_words, &no_io(), 4, [32, 1, 1]);
    assert_eq!(
        atomic_loads(&m_bs.words),
        vec![(SCOPE_DEVICE, MEMORY_SEMANTICS_DEVICE_ACQUIRE)]
    );
    const BASE: u64 = 0x2_0000;
    let push = [BASE as u32, (BASE >> 32) as u32, 16, 0];
    let mut memory = BTreeMap::from([(BASE, 0u32)]);
    let reads = Arc::new(AtomicUsize::new(0));
    let reads_hook = Arc::clone(&reads);
    with_atomic_load_hook(
        move |addr, mem| {
            if addr == BASE && reads_hook.fetch_add(1, Ordering::Relaxed) + 1 == 3 {
                mem.insert(BASE, 1);
            }
        },
        || eval_spirv(&m_bs.words, &push, &mut memory),
    );
    assert_eq!(memory[&(BASE + 4)], 3);

    // 7. Accumulator (`v_fmac_f32`) reads its destination's old value.
    let mut fmac_words = vec![vop1(0x01, 1, INLINE_0), vop1(0x01, 2, INLINE_0)];
    fmac_words.extend(mubuf(0x0C, 2, 1, 0, NULL, 0, true, true, false)); // 2..=3
    fmac_words.push(vop2(0x2B, 2, 256 + 1, 1)); // 4: v_fmac_f32 v2, v1, v1
    fmac_words.extend([vopc(0xC2, INLINE_0, 2), sopp(0x07, -5), S_ENDPGM]);
    let m_fmac = emit_checked_compute("wait_fmac", &fmac_words, &no_io(), 4, [32, 1, 1]);
    assert_eq!(
        atomic_loads(&m_fmac.words),
        vec![(SCOPE_DEVICE, MEMORY_SEMANTICS_DEVICE_ACQUIRE)]
    );
}

#[test]
fn wide_and_subword_wait_loads_emit_per_dword_atomics_with_bounds() {
    // 1. Wide `buffer_load_dwordx4` deciding a wait loop on dword 3 (v7).
    let mut wide_words = vec![vop1(0x01, 1, INLINE_0)]; // 0: v1 = 0
    wide_words.extend(mubuf(0x0E, 4, 1, 0, NULL, 0, true, true, false)); // 1..=2: load v[4:7] glc
    wide_words.extend([
        vopc(0xC2, INLINE_0, 7),      // 3: v_cmp_eq_u32 vcc_lo, 0, v7
        sopp(0x07, -4),               // 4: s_cbranch_vccnz word 1
        vop1(0x01, 1, INLINE_0 + 16), // 5: v1 = 16
    ]);
    wide_words.extend(mubuf(0x1C, 4, 1, 0, NULL, 0, true, false, false)); // 6..=7: store v4 at +16
    wide_words.push(S_ENDPGM);
    let m_wide = emit_checked_compute("wait_wide_x4", &wide_words, &no_io(), 4, [32, 1, 1]);
    assert_eq!(
        atomic_loads(&m_wide.words),
        vec![(SCOPE_DEVICE, MEMORY_SEMANTICS_DEVICE_ACQUIRE); 4]
    );
    const BASE: u64 = 0x3_0000;
    let push = [BASE as u32, (BASE >> 32) as u32, 32, 0];
    let mut memory = BTreeMap::from([(BASE, 0u32), (BASE + 12, 0u32)]);
    let reads = Arc::new(AtomicUsize::new(0));
    let reads_hook = Arc::clone(&reads);
    with_atomic_load_hook(
        move |addr, mem| {
            if addr == BASE && reads_hook.fetch_add(1, Ordering::Relaxed) + 1 == 3 {
                mem.insert(BASE, 0x1122_3344);
                mem.insert(BASE + 12, 1);
            }
        },
        || eval_spirv(&m_wide.words, &push, &mut memory),
    );
    assert_eq!(reads.load(Ordering::Relaxed), 3);
    assert_eq!(memory[&(BASE + 16)], 0x1122_3344);

    // 2. Sub-dword `buffer_load_ubyte` at byte offset 2 reads containing dword atomically.
    let mut sub_words = vec![vop1(0x01, 1, INLINE_0 + 2)]; // 0: v1 = 2
    sub_words.extend(mubuf(0x08, 2, 1, 0, NULL, 0, true, true, false)); // 1..=2: load_ubyte glc
    sub_words.extend([
        vopc(0xC2, INLINE_0, 2),     // 3: v_cmp_eq_u32 vcc_lo, 0, v2
        sopp(0x07, -4),              // 4: s_cbranch_vccnz word 1
        vop1(0x01, 1, INLINE_0 + 4), // 5: v1 = 4
    ]);
    sub_words.extend(mubuf(0x1C, 2, 1, 0, NULL, 0, true, false, false)); // 6..=7: store v2 at +4
    sub_words.push(S_ENDPGM);
    let m_sub = emit_checked_compute("wait_subword_u8", &sub_words, &no_io(), 4, [32, 1, 1]);
    assert_eq!(
        atomic_loads(&m_sub.words),
        vec![(SCOPE_DEVICE, MEMORY_SEMANTICS_DEVICE_ACQUIRE)]
    );
    let mut memory = BTreeMap::from([(BASE, 0x0000_00AAu32)]);
    let reads = Arc::new(AtomicUsize::new(0));
    let reads_hook = Arc::clone(&reads);
    with_atomic_load_hook(
        move |addr, mem| {
            if addr == BASE && reads_hook.fetch_add(1, Ordering::Relaxed) + 1 == 3 {
                mem.insert(BASE, 0x0055_00AA);
            }
        },
        || eval_spirv(&m_sub.words, &push, &mut memory),
    );
    assert_eq!(memory[&(BASE + 4)], 0x55);

    // 3. Out-of-range coherent wait load returns 0 without dereferencing memory.
    let mut oob_words = vec![vop1(0x01, 1, INLINE_0)]; // 0: v1 = 0
    // 1..=2 (L): buffer_load_dword v2, v1, s[0:3], null offen glc
    oob_words.extend(mubuf(0x0C, 2, 1, 0, NULL, 0, true, true, false));
    oob_words.extend([
        vopc(0xC2, INLINE_1, 2), // 3: v_cmp_eq_u32 vcc_lo, 1, v2 (0 != 1 -> false)
        sopp(0x07, -4),          // 4: s_cbranch_vccnz word 1 (exits immediately when v2 == 0)
        vop1(0x01, 3, INLINE_0), // 5: v3 = 0
    ]);
    // 6..=7: global_store_dword v3, v2, s[4:5] -> store loaded OOB result into output ptr s[4:5]
    oob_words.extend(global_mem(0x1C, 0, 3, 2, 4, 0, false, false));
    oob_words.push(S_ENDPGM);
    let m_oob = emit_checked_compute("wait_oob_zero", &oob_words, &no_io(), 6, [32, 1, 1]);
    assert_eq!(
        atomic_loads(&m_oob.words),
        vec![(SCOPE_DEVICE, MEMORY_SEMANTICS_DEVICE_ACQUIRE)]
    );
    const OUT: u64 = 0x4_0000;
    // V# has num_records = 0 (out of bounds): must return 0 without reading BASE.
    let oob_push = [
        BASE as u32,
        (BASE >> 32) as u32,
        0,
        0,
        OUT as u32,
        (OUT >> 32) as u32,
    ];
    let mut memory = BTreeMap::from([(BASE, 0xDEAD_BEEFu32), (OUT, 0xFFFF_FFFFu32)]);
    eval_spirv(&m_oob.words, &oob_push, &mut memory);
    assert_eq!(memory[&OUT], 0);
}

#[test]
fn global_and_scalar_wait_loads_emit_acquire_atomics() {
    const BASE: u64 = 0x5_0000;
    let push = [BASE as u32, (BASE >> 32) as u32];

    // 1. Aligned `global_load_dword` uses the single-atomic fast path.
    let mut glb_words = vec![vop1(0x01, 1, INLINE_0)]; // 0: v1 = 0
    glb_words.extend(global_mem(0x0C, 2, 1, 0, 0, 0, true, false)); // 1..=2: load v2 glc
    glb_words.extend([
        vopc(0xC2, INLINE_0, 2),     // 3: v2 == 0
        sopp(0x07, -4),              // 4: s_cbranch_vccnz word 1
        vop1(0x01, 1, INLINE_0 + 4), // 5: v1 = 4
    ]);
    glb_words.extend(global_mem(0x1C, 0, 1, 2, 0, 0, false, false)); // 6..=7: store v2 at +4
    glb_words.push(S_ENDPGM);
    let m_glb = emit_checked_compute("wait_global_dw", &glb_words, &no_io(), 2, [32, 1, 1]);
    let glb_atomics = atomic_loads(&m_glb.words);
    assert!(!glb_atomics.is_empty());
    assert!(
        glb_atomics
            .iter()
            .all(|&a| a == (SCOPE_DEVICE, MEMORY_SEMANTICS_DEVICE_ACQUIRE))
    );
    let mut memory = BTreeMap::from([(BASE, 0u32)]);
    let reads = Arc::new(AtomicUsize::new(0));
    let reads_hook = Arc::clone(&reads);
    with_atomic_load_hook(
        move |addr, mem| {
            assert_eq!(addr, BASE, "aligned fast path must only read BASE");
            if reads_hook.fetch_add(1, Ordering::Relaxed) + 1 == 3 {
                mem.insert(BASE, 7);
            }
        },
        || eval_spirv(&m_glb.words, &push, &mut memory),
    );
    assert_eq!(reads.load(Ordering::Relaxed), 3);
    assert_eq!(memory[&(BASE + 4)], 7);

    // 2. Wide `global_load_dwordx2` loads both dwords via acquire atomics.
    let mut glb2_words = vec![vop1(0x01, 1, INLINE_0)];
    glb2_words.extend(global_mem(0x0D, 2, 1, 0, 0, 0, true, false)); // 1..=2: v[2:3]
    glb2_words.extend([
        vopc(0xC2, INLINE_0, 3),     // 3: v3 == 0
        sopp(0x07, -4),              // 4: s_cbranch_vccnz word 1
        vop1(0x01, 1, INLINE_0 + 8), // 5: v1 = 8
    ]);
    glb2_words.extend(global_mem(0x1C, 0, 1, 2, 0, 0, false, false)); // 6..=7: store v2 at +8
    glb2_words.push(S_ENDPGM);
    let m_glb2 = emit_checked_compute("wait_global_x2", &glb2_words, &no_io(), 2, [32, 1, 1]);
    let glb2_atomics = atomic_loads(&m_glb2.words);
    assert!(!glb2_atomics.is_empty());
    assert!(
        glb2_atomics
            .iter()
            .all(|&a| a == (SCOPE_DEVICE, MEMORY_SEMANTICS_DEVICE_ACQUIRE))
    );
    let mut memory = BTreeMap::from([(BASE, 0u32), (BASE + 4, 0u32)]);
    let reads = Arc::new(AtomicUsize::new(0));
    let reads_hook = Arc::clone(&reads);
    with_atomic_load_hook(
        move |addr, mem| {
            assert!(addr == BASE || addr == BASE + 4);
            if addr == BASE && reads_hook.fetch_add(1, Ordering::Relaxed) + 1 == 3 {
                mem.insert(BASE, 0xAABB_CCDD);
                mem.insert(BASE + 4, 1);
            }
        },
        || eval_spirv(&m_glb2.words, &push, &mut memory),
    );
    assert_eq!(reads.load(Ordering::Relaxed), 3);
    assert_eq!(memory[&(BASE + 8)], 0xAABB_CCDD);

    // 3. Scalar `s_load_dword` deciding a loop emits inline OpAtomicLoad.
    let mut smem_words = vec![sop1(0x03, 4, INLINE_0)]; // 0: s4 = 0
    smem_words.extend(smem(0x00, 4, 0, 0, true, false)); // 1..=2: s_load_dword s4, s[0:1], 0 glc
    smem_words.extend([
        sopc(0x06, 4, INLINE_0),     // 3: s_cmp_eq_u32 s4, 0
        sopp(0x05, -4),              // 4: s_cbranch_scc1 word 1
        vop1(0x01, 1, INLINE_0 + 4), // 5: v1 = 4
        vop1(0x01, 2, 4),            // 6: v2 = s4
    ]);
    smem_words.extend(global_mem(0x1C, 0, 1, 2, 0, 0, false, false));
    smem_words.push(S_ENDPGM);
    let m_smem = emit_checked_compute("wait_s_load", &smem_words, &no_io(), 2, [32, 1, 1]);
    assert_eq!(
        atomic_loads(&m_smem.words),
        vec![(SCOPE_DEVICE, MEMORY_SEMANTICS_DEVICE_ACQUIRE)]
    );
    let mut memory = BTreeMap::from([(BASE, 0u32)]);
    let reads = Arc::new(AtomicUsize::new(0));
    let reads_hook = Arc::clone(&reads);
    with_atomic_load_hook(
        move |addr, mem| {
            if addr == BASE && reads_hook.fetch_add(1, Ordering::Relaxed) + 1 == 3 {
                mem.insert(BASE, 9);
            }
        },
        || eval_spirv(&m_smem.words, &push, &mut memory),
    );
    assert_eq!(memory[&(BASE + 4)], 9);
}

#[test]
fn counter_only_loop_and_non_loop_coherent_loads_emit_identical_words() {
    // 1. Loop ending by counter only: no atomic load, byte-identical to plain load.
    let make_counted = |glc: bool, dlc: bool| {
        let mut w = vec![
            sop1(0x03, 4, INLINE_0), // 0: s4 = 0
            vop1(0x01, 1, INLINE_0), // 1: v1 = 0
        ];
        w.extend(mubuf(0x0C, 2, 1, 0, NULL, 0, true, glc, dlc)); // 2..=3
        w.extend([
            sop2(0x00, 4, 4, INLINE_1),  // 4: s4 += 1
            sopc(0x0A, 4, INLINE_0 + 4), // 5: s4 < 4
            sopp(0x05, -5),              // 6: s_cbranch_scc1 word 2
            S_ENDPGM,
        ]);
        w
    };
    let m_plain = emit_checked_compute(
        "wait_counted_plain",
        &make_counted(false, false),
        &no_io(),
        4,
        [32, 1, 1],
    );
    let m_coherent = emit_checked_compute(
        "wait_counted_coherent",
        &make_counted(true, true),
        &no_io(),
        4,
        [32, 1, 1],
    );
    assert!(atomic_loads(&m_coherent.words).is_empty());
    assert_eq!(
        m_coherent.words, m_plain.words,
        "counter-only loop must emit identical SPIR-V words"
    );

    // 2. Coherent loads outside loops emit byte-identical words to plain loads.
    let make_straight = |glc: bool, dlc: bool| {
        let mut w = vec![vop1(0x01, 1, INLINE_0)];
        w.extend(mubuf(0x0C, 2, 1, 0, NULL, 0, true, glc, dlc));
        w.extend(global_mem(0x0C, 3, 1, 0, 4, 0, glc, dlc));
        w.extend(smem(0x08, 8, 0, 0, glc, dlc));
        w.extend(smem(0x00, 9, 4, 0, glc, dlc));
        w.extend([vop1(0x01, 4, 8), vop1(0x01, 5, 9), S_ENDPGM]);
        w
    };
    let s_plain = emit_checked_compute(
        "wait_straight_plain",
        &make_straight(false, false),
        &no_io(),
        6,
        [32, 1, 1],
    );
    let s_coherent = emit_checked_compute(
        "wait_straight_coherent",
        &make_straight(true, true),
        &no_io(),
        6,
        [32, 1, 1],
    );
    assert_eq!(
        s_coherent.words, s_plain.words,
        "coherent loads outside wait loops must emit identical SPIR-V words"
    );
}

#[test]
fn unaligned_global_wait_load_assembles_bytes_without_unaligned_atomic() {
    const BASE: u64 = 0x5_8000;
    let push = [BASE as u32, (BASE >> 32) as u32];
    let expected = [0x3322_1100u32, 0x4433_2211, 0x5544_3322, 0x6655_4433];

    for (byte_off, &want) in expected.iter().enumerate() {
        let mut words = vec![vop1(0x01, 1, INLINE_0 + byte_off as u32)]; // 0: v1 = byte_off
        words.extend(global_mem(0x0C, 2, 1, 0, 0, 0, true, false)); // 1..=2: load v2 glc
        words.extend([
            vopc(0xC2, INLINE_0, 2),      // 3: v2 == 0
            sopp(0x07, -4),               // 4: s_cbranch_vccnz word 1
            vop1(0x01, 1, INLINE_0 + 16), // 5: v1 = 16
        ]);
        words.extend(global_mem(0x1C, 0, 1, 2, 0, 0, false, false)); // 6..=7: store v2 at +16
        words.push(S_ENDPGM);
        let label = format!("wait_global_off_{byte_off}");
        let module = emit_checked_compute(&label, &words, &no_io(), 2, [32, 1, 1]);

        let mut memory = BTreeMap::from([(BASE, 0u32), (BASE + 4, 0u32)]);
        let reads = Arc::new(AtomicUsize::new(0));
        let reads_hook = Arc::clone(&reads);
        with_atomic_load_hook(
            move |addr, mem| {
                assert_eq!(addr % 4, 0, "atomic load must be 4-byte aligned");
                if byte_off == 0 {
                    assert_eq!(addr, BASE, "aligned fast path must not touch BASE + 4");
                }
                if addr == BASE && reads_hook.fetch_add(1, Ordering::Relaxed) + 1 == 3 {
                    mem.insert(BASE, 0x3322_1100);
                    mem.insert(BASE + 4, 0x7766_5544);
                }
            },
            || eval_spirv(&module.words, &push, &mut memory),
        );
        assert_eq!(reads.load(Ordering::Relaxed), 3);
        assert_eq!(memory[&(BASE + 16)], want, "byte offset {byte_off}");
    }

    // Wide `global_load_dwordx2` at unaligned offset +2 assembles both dwords.
    let mut wide = vec![vop1(0x01, 1, INLINE_0 + 2)]; // 0: v1 = 2
    wide.extend(global_mem(0x0D, 2, 1, 0, 0, 0, true, false)); // 1..=2: load v[2:3] glc
    wide.extend([
        vopc(0xC2, INLINE_0, 3),      // 3: v3 == 0
        sopp(0x07, -4),               // 4: s_cbranch_vccnz word 1
        vop1(0x01, 1, INLINE_0 + 16), // 5: v1 = 16
    ]);
    wide.extend(global_mem(0x1C, 0, 1, 2, 0, 0, false, false)); // 6..=7: store v2 at +16
    wide.push(vop1(0x01, 1, INLINE_0 + 20)); // 8: v1 = 20
    wide.extend(global_mem(0x1C, 0, 1, 3, 0, 0, false, false)); // 9..=10: store v3 at +20
    wide.push(S_ENDPGM);
    let m_wide = emit_checked_compute("wait_global_x2_unaligned", &wide, &no_io(), 2, [32, 1, 1]);
    let mut memory = BTreeMap::from([(BASE, 0u32), (BASE + 4, 0u32), (BASE + 8, 0u32)]);
    let reads = Arc::new(AtomicUsize::new(0));
    let reads_hook = Arc::clone(&reads);
    with_atomic_load_hook(
        move |addr, mem| {
            assert_eq!(addr % 4, 0, "atomic load must be 4-byte aligned");
            if addr == BASE && reads_hook.fetch_add(1, Ordering::Relaxed) + 1 == 3 {
                mem.insert(BASE, 0x3322_1100);
                mem.insert(BASE + 4, 0x7766_5544);
                mem.insert(BASE + 8, 0xBBAA_9988);
            }
        },
        || eval_spirv(&m_wide.words, &push, &mut memory),
    );
    assert_eq!(memory[&(BASE + 16)], 0x5544_3322);
    assert_eq!(memory[&(BASE + 20)], 0x9988_7766);
}

#[test]
fn entry_exec_and_saveexec_restore_keep_word_identity() {
    let make_program = |glc: bool| {
        let mut w = vec![
            sop1(0x03, 4, INLINE_0), // 0: s4 = 0
            vop1(0x01, 1, INLINE_0), // 1: v1 = 0
        ];
        // Loop 1 (word 2): under unmodified entry EXEC, v2 is fully overwritten.
        w.extend(mubuf(0x0C, 2, 1, 0, NULL, 0, true, glc, false)); // 2..=3
        w.extend([
            vop1(0x01, 2, 4),           // 4: v_mov_b32 v2, s4
            sop2(0x00, 4, 4, INLINE_1), // 5: s4 += 1
            vopc(0xC2, INLINE_0, 2),    // 6: v2 == 0
            sopp(0x07, -6),             // 7: s_cbranch_vccnz word 2
            // Unrelated saveexec + restore:
            sop1(0x3C, 5, VCC_LO),      // 8: s_and_saveexec_b32 s5, vcc_lo
            vop1(0x01, 3, INLINE_1),    // 9: v3 = 1
            sop1(0x03, EXEC_LO, 5),     // 10: s_mov_b32 exec_lo, s5
            // Loop 2 (word 12): under restored full EXEC, v2 is fully overwritten.
            sop1(0x03, 4, INLINE_0),    // 11: s4 = 0
        ]);
        w.extend(mubuf(0x0C, 2, 1, 0, NULL, 0, true, glc, false)); // 12..=13
        w.extend([
            vop1(0x01, 2, 4),           // 14: v_mov_b32 v2, s4
            sop2(0x00, 4, 4, INLINE_1), // 15: s4 += 1
            vopc(0xC2, INLINE_0, 2),    // 16: v2 == 0
            sopp(0x07, -6),             // 17: s_cbranch_vccnz word 12
            S_ENDPGM,
        ]);
        w
    };
    let m_plain = emit_checked_compute(
        "wait_entry_exec_plain",
        &make_program(false),
        &no_io(),
        4,
        [32, 1, 1],
    );
    let m_glc = emit_checked_compute(
        "wait_entry_exec_glc",
        &make_program(true),
        &no_io(),
        4,
        [32, 1, 1],
    );
    assert!(atomic_loads(&m_glc.words).is_empty());
    assert_eq!(
        m_glc.words, m_plain.words,
        "full overwrites under entry/restored EXEC must keep identical SPIR-V words"
    );
}

#[test]
fn widened_exec_wait_loop_emits_acquire_atomic() {
    // Save entry EXEC, widen EXEC via `s_mov_b32 exec_lo, -1`, load under
    // widened EXEC, restore entry EXEC for `v_mov_b32 v2, 1`, then widen again
    // and test `v2`. Because EXEC widens, entry EXEC is not a full overwrite.
    let mut words = vec![
        vop1(0x01, 1, INLINE_0),        // 0: v1 = 0
        sop1(0x03, 4, EXEC_LO),         // 1: s_mov_b32 s4, exec_lo
        sop1(0x03, EXEC_LO, INLINE_NEG1), // 2: s_mov_b32 exec_lo, -1
    ];
    // 3..=4 (L): buffer_load_dword v2, v1, s[0:3], null offen glc
    words.extend(mubuf(0x0C, 2, 1, 0, NULL, 0, true, true, false));
    words.extend([
        sop1(0x03, EXEC_LO, 4),           // 5: s_mov_b32 exec_lo, s4 (entry EXEC)
        vop1(0x01, 2, INLINE_1),          // 6: v_mov_b32 v2, 1 (partial vs widened EXEC)
        sop1(0x03, EXEC_LO, INLINE_NEG1), // 7: s_mov_b32 exec_lo, -1
        vopc(0xC5, INLINE_1, 2),          // 8: v_cmp_ne_u32 vcc_lo, 1, v2
        sopp(0x07, -7),                   // 9: s_cbranch_vccnz word 3
        S_ENDPGM,
    ]);
    let module = emit_checked_compute("wait_widened_exec", &words, &no_io(), 4, [32, 1, 1]);
    assert_eq!(
        atomic_loads(&module.words),
        vec![(SCOPE_DEVICE, MEMORY_SEMANTICS_DEVICE_ACQUIRE)]
    );
}

#[test]
fn coherent_stores_without_wait_loop_emit_identical_words() {
    let make_writer = |glc: bool, dlc: bool| {
        let mut w = vec![
            vop1(0x01, 1, INLINE_0),      // v1 = 0
            vop1(0x01, 2, INLINE_0 + 4),  // v2 = 4
            vop1(0x01, 3, INLINE_0 + 8),  // v3 = 8
            vop1(0x01, 4, INLINE_0 + 9),  // v4 = 9 (byte offset)
            vop1(0x01, 8, INLINE_0 + 10), // v8 = 10 (short offset)
            vop1(0x01, 5, INLINE_0 + 42),
            vop1(0x01, 6, INLINE_1),
            vop1(0x01, 7, INLINE_0 + 5),
        ];
        w.extend(mubuf(0x1C, 5, 1, 0, NULL, 0, true, glc, dlc)); // buffer_store_dword
        w.extend(mubuf(0x1C, 6, 2, 0, NULL, 0, true, glc, dlc)); // buffer_store_dword
        w.extend(global_mem(0x1C, 0, 3, 6, 4, 0, glc, dlc)); // global_store_dword
        w.extend(mubuf(0x18, 7, 4, 0, NULL, 0, true, glc, dlc)); // buffer_store_byte
        w.extend(mubuf(0x1A, 7, 8, 0, NULL, 0, true, glc, dlc)); // buffer_store_short
        w.extend(global_mem(0x18, 0, 1, 7, 4, 0, glc, dlc)); // global_store_byte
        w.push(S_ENDPGM);
        w
    };

    let m_plain = emit_checked_compute(
        "wait_store_plain",
        &make_writer(false, false),
        &no_io(),
        6,
        [32, 1, 1],
    );
    let m_coh = emit_checked_compute(
        "wait_store_glc",
        &make_writer(true, true),
        &no_io(),
        6,
        [32, 1, 1],
    );
    assert_eq!(
        m_coh.words, m_plain.words,
        "glc/dlc stores without a wait loop must emit identical SPIR-V words"
    );

    const BASE: u64 = 0x6_0000;
    const GLB: u64 = 0x7_0000;
    let push = [
        BASE as u32,
        (BASE >> 32) as u32,
        32,
        0,
        GLB as u32,
        (GLB >> 32) as u32,
    ];
    let mut memory = BTreeMap::from([(BASE + 8, 0u32), (GLB, 0u32)]);
    eval_spirv(&m_coh.words, &push, &mut memory);
    assert_eq!(memory[&BASE], 42);
    assert_eq!(memory[&(BASE + 4)], 1);
    assert_eq!(memory[&(GLB + 8)], 1);
    assert_eq!(memory[&(BASE + 8)], (5 << 8) | (5 << 16));
    assert_eq!(memory[&GLB], 5);
}

#[test]
fn wait_loop_works_with_loop_limit() {
    let mut words = vec![vop1(0x01, 1, INLINE_0)];
    words.extend(mubuf(0x0C, 2, 1, 0, NULL, 0, true, true, false)); // 1..=2
    words.extend([vopc(0xC2, INLINE_0, 2), sopp(0x07, -4), S_ENDPGM]);

    let program = build(&words, false);
    let options = EmitOptions::default().with_loop_limit(NonZeroU32::new(5).unwrap());
    let module = emit_compute_with_options(&program, &no_io(), 4, [32, 1, 1], 0, options)
        .expect("emit bounded wait loop");
    validate_vulkan_spirv("wait_loop_limit", &module.words);

    assert_eq!(module.loop_bound, LoopBound::Loops(1));
    assert_eq!(
        atomic_loads(&module.words),
        vec![(SCOPE_DEVICE, MEMORY_SEMANTICS_DEVICE_ACQUIRE)]
    );

    const BASE: u64 = 0x8_0000;
    let push = [BASE as u32, (BASE >> 32) as u32, 16, 0];
    let mut memory = BTreeMap::from([(BASE, 0u32)]);
    let reads = Arc::new(AtomicUsize::new(0));
    let reads_hook = Arc::clone(&reads);
    with_atomic_load_hook(
        move |addr, _| {
            if addr == BASE {
                reads_hook.fetch_add(1, Ordering::Relaxed);
            }
        },
        || eval_spirv(&module.words, &push, &mut memory),
    );
    assert_eq!(reads.load(Ordering::Relaxed), 5);
}

#[test]
fn image_and_lds_coherent_wait_loops_stay_refused() {
    // 1. Coherent `image_load` deciding a wait loop stays refused.
    let img_words = [
        vop1(0x01, 1, INLINE_0),
        0xF000_3108, // image_load v0, v1, s[0:7] dmask:0x1 dim:2D unorm glc
        0x0000_0001,
        vopc(0xC2, INLINE_0, 0),
        sopp(0x07, -4),
        S_ENDPGM,
    ];
    let img_code: Vec<u8> = img_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    assert_eq!(
        crate::ir::build(&img_code, false, 256),
        Err(ShaderError::Unsupported {
            offset: 4,
            what: "coherent load in a wait loop",
        })
    );

    // 2. Coherent `buffer_load_dword lds glc` inside a loop stays refused.
    let mut lds_words = vec![vop1(0x01, 1, INLINE_0)];
    let [w0, w1] = mubuf(0x0C, 0, 1, 0, NULL, 0, true, true, false);
    lds_words.extend([w0 | (1 << 16), w1, vopc(0xC2, INLINE_0, 1), sopp(0x07, -4), S_ENDPGM]);
    let lds_code: Vec<u8> = lds_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    assert_eq!(
        crate::ir::build(&lds_code, false, 256),
        Err(ShaderError::Unsupported {
            offset: 4,
            what: "coherent load in a wait loop",
        })
    );
}

#[test]
fn global_atomic_load_vec_unaligned_and_aligned_reconstruction() {
    const BASE: u64 = 0x6_0000;
    const OUT: u64 = 0x6_0040;
    let src_bytes: [u8; 20] = (1u8..=20).collect::<Vec<_>>().try_into().unwrap();
    let src_words: [u32; 5] = std::array::from_fn(|i| {
        u32::from_le_bytes([
            src_bytes[i * 4],
            src_bytes[i * 4 + 1],
            src_bytes[i * 4 + 2],
            src_bytes[i * 4 + 3],
        ])
    });

    for (width, load_op, store_op) in [(2u32, 0x0Du32, 0x1Du32), (3, 0x0F, 0x1F), (4, 0x0E, 0x1E)] {
        let mut words = vec![vop1(0x01, 1, 2)]; // 0: v1 = s2 (byte offset rem)
        words.extend(global_mem(load_op, 4, 1, 0, 0, 0, true, false)); // 1..=2: load v[4..4+width] glc
        let last_reg = 4 + width - 1;
        words.extend([
            vopc(0xC2, INLINE_0, last_reg), // 3: last dword == 0 (never matches non-zero test bytes)
            sopp(0x07, -4),                 // 4: s_cbranch_vccnz word 1
            vop1(0x01, 1, INLINE_0 + 64),   // 5: v1 = 64 (OUT - BASE)
        ]);
        words.extend(global_mem(store_op, 0, 1, 4, 0, 0, false, false)); // 6..=7: store v[4..4+width]
        words.push(S_ENDPGM);

        let label = format!("wait_global_unaligned_x{width}");
        let module = emit_checked_compute(&label, &words, &no_io(), 3, [32, 1, 1]);
        let atomics = atomic_loads(&module.words);
        assert!(
            !atomics.is_empty()
                && atomics
                    .iter()
                    .all(|&a| a == (SCOPE_DEVICE, MEMORY_SEMANTICS_DEVICE_ACQUIRE)),
            "{label}: expected Device-scope Acquire atomic loads"
        );

        for rem in [0u32, 1, 2, 3] {
            let mut memory = BTreeMap::new();
            for (i, &w) in src_words.iter().enumerate() {
                memory.insert(BASE + (i as u64) * 4, w);
            }
            let push = [BASE as u32, (BASE >> 32) as u32, rem];
            eval_spirv(&module.words, &push, &mut memory);
            for i in 0..width {
                let off = (rem + i * 4) as usize;
                let expected = u32::from_le_bytes([
                    src_bytes[off],
                    src_bytes[off + 1],
                    src_bytes[off + 2],
                    src_bytes[off + 3],
                ]);
                assert_eq!(
                    memory.get(&(OUT + u64::from(i * 4))).copied(),
                    Some(expected),
                    "{label} rem={rem} dword={i}"
                );
            }
        }
    }
}
