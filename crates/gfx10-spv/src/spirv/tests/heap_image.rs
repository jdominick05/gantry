//! RFC 0013 G2: a T# and an S# loaded from a descriptor heap feed
//! `image_load`, `image_sample` and `image_store` exactly as a table's do.
//!
//! The checks are values. Each program runs on the small SPIR-V interpreter in
//! `root.rs` against hand-written record bytes (RFC 0008 section 4: 32-byte
//! view records, 16-byte sampler records), and what it reads or writes is
//! compared with a CPU model of RFC 0005 section 4 (the slot is word 0, the
//! extent comes from words 1 and 2) and, for the loads and samples, with a
//! second implementation of the same slice: the same instructions reading the
//! same record through a table pointer (`TablePtr32`, `SamplerTablePtr32`)
//! instead of a heap root. Refusals are asserted by name.
//!
//! `bin/texsample/heap.rs` runs the same three programs on a device; change
//! both.

use super::root::{root_interp, s_load_soffset, s_mov_const, v_mov_const, v_mov_sgpr};
use super::*;
use crate::spirv::{HeapBinding, HeapKind};
use std::collections::HashMap;

/// The resource heap's address (high dword nonzero) and size: seven 32-byte
/// records (see `records`), record 5 never written.
const RESOURCES: u64 = 0x0000_0001_0000_1000;
const RESOURCE_BYTES: u32 = 7 * 32;
/// The sampler heap: three 16-byte records and a fourth that is never written.
const SAMPLERS: u64 = 0x0000_0002_0000_2000;
const SAMPLER_BYTES: u32 = 3 * 16;
const OUT: u64 = 0x0000_0004_0000_4000;
/// Two texels of four floats, the buffers the heap's V#s name.
const DATA: u64 = 0x0000_0003_0000_3000;

/// `s_lshl_b32 sdst, ssrc, shift`.
pub(super) const fn s_lshl(sdst: u32, ssrc: u32, shift: u32) -> u32 {
    0x8F00_0000 | (sdst << 16) | ((128 + shift) << 8) | ssrc
}

/// `image_*` word pair, 2D, `dmask:0xf`.
pub(super) const fn mimg(op: u32, vdata: u32, vaddr: u32, srsrc: u32, ssamp: u32) -> [u32; 2] {
    [
        0xF000_0000 | (op << 18) | (0xF << 8) | (1 << 3),
        vaddr | (vdata << 8) | ((srsrc >> 2) << 16) | ((ssamp >> 2) << 21),
    ]
}

pub(super) const IMAGE_LOAD: u32 = 0x00;
const IMAGE_STORE: u32 = 0x08;
pub(super) const IMAGE_SAMPLE: u32 = 0x20;
const BUFFER_LOAD_DWORDX4: u32 = 0x0E;
pub(super) const BUFFER_STORE_DWORDX4: u32 = 0x1E;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Use {
    Load,
    Sample,
    Store,
}

/// Where the program finds its descriptors.
#[derive(Clone, Copy, Debug)]
enum Source {
    /// Heap roots at `s8` and `s10` (one SGPR each, the high dwords set by
    /// the program); the T# index is root constant 0 and constant 1 is the S#
    /// index (a sample) or the V# index (a store).
    Heap,
    /// A table pointer at `s4` and a sampler table pointer at `s5`; the
    /// records sit at byte offsets `t` and `s` of them.
    Table { t: u32, s: u32 },
}

/// `Sample`: `out[c4] = image_sample(T#, S#, (c2, c3))`; `Load`: `out[c4] =
/// image_load(T#, (c2, c3))`; `Store`: `image_store(T#, (c2, c3), texel)` with
/// the texel `buffer_load_dwordx4` reads through the V# at heap index c1. The
/// output is a root descriptor.
fn words(use_: Use, source: Source) -> Vec<u32> {
    let mut w = Vec::new();
    match source {
        Source::Heap => {
            w.push(s_mov_const(9, 128));
            w.push(s_mov_const(11, 128));
            w.push(s_lshl(7, 16, 5));
            w.extend(s_load_soffset(3, 24, 8, 7));
            match use_ {
                Use::Sample => {
                    w.push(s_lshl(6, 17, 4));
                    w.extend(s_load_soffset(2, 32, 10, 6));
                }
                Use::Store => {
                    w.push(s_lshl(6, 17, 5));
                    w.extend(s_load_soffset(2, 32, 8, 6));
                }
                Use::Load => {}
            }
        }
        Source::Table { t, s } => {
            w.push(super::root::s_mov_sgpr(6, 4));
            w.push(s_mov_const(7, 128));
            w.extend(super::root::s_load(3, 24, 6, t as i32));
            if use_ == Use::Sample {
                w.push(super::root::s_mov_sgpr(12, 5));
                w.push(s_mov_const(13, 128));
                w.extend(super::root::s_load(2, 32, 12, s as i32));
            }
        }
    }
    w.push(s_lshl(5, 20, 4)); // the output slot, in bytes
    w.push(v_mov_sgpr(2, 18));
    w.push(v_mov_sgpr(3, 19));
    match use_ {
        Use::Sample => w.extend(mimg(IMAGE_SAMPLE, 4, 2, 24, 32)),
        Use::Load => w.extend(mimg(IMAGE_LOAD, 4, 2, 24, 0)),
        Use::Store => {
            w.push(v_mov_const(1, 128)); // v1 = 0
            w.extend(mubuf_word(BUFFER_LOAD_DWORDX4, 4, 1, 32, 0, true));
            w.extend(mimg(IMAGE_STORE, 4, 2, 24, 0));
        }
    }
    if use_ != Use::Store {
        w.push(v_mov_sgpr(1, 5));
        w.extend(mubuf_word(BUFFER_STORE_DWORDX4, 4, 1, 40, 0, true));
    }
    w.push(0xBF81_0000);
    w
}

fn heap_root() -> RootBlock {
    RootBlock::layout(
        &[
            RootShape::Heap(HeapKind::Resource),
            RootShape::Heap(HeapKind::Sampler),
            RootShape::Constants(5),
            RootShape::Descriptor,
        ],
        false,
    )
    .expect("layout")
}

fn heap_bindings() -> Vec<(u8, SgprBinding)> {
    let mut bindings = vec![
        (8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 })),
        (10, SgprBinding::Heap(HeapBinding::Ptr32 { field: 1 })),
    ];
    bindings.extend((0..5).map(|d| (16 + d as u8, SgprBinding::Constant { field: 2, dword: d })));
    bindings.extend((0..4).map(|d| (40 + d as u8, SgprBinding::Descriptor { field: 3, dword: d })));
    bindings
}

fn table_root() -> RootBlock {
    RootBlock::layout(
        &[
            RootShape::Table(1),
            RootShape::Constants(5),
            RootShape::Descriptor,
        ],
        true,
    )
    .expect("layout")
}

fn table_bindings() -> Vec<(u8, SgprBinding)> {
    let mut bindings = vec![
        (4, SgprBinding::TablePtr32 { field: 0, range: 0 }),
        (5, SgprBinding::SamplerTablePtr32),
    ];
    bindings.extend((0..5).map(|d| (16 + d as u8, SgprBinding::Constant { field: 1, dword: d })));
    bindings.extend((0..4).map(|d| (40 + d as u8, SgprBinding::Descriptor { field: 2, dword: d })));
    bindings
}

/// A T# record's words (RFC 0005 section 4.2 and 4.4): the slot, the packed
/// extent of a `w` x `h` image (width - 1 is word 1 bits 31:30 under word 2
/// bits 13:0 shifted up two, height - 1 is word 2 bits 29:14), and zeros; a
/// storage T# adds nothing the shader reads but word 1's format field, left
/// zero (a float format).
pub(super) fn t_record(slot: u32, w: u32, h: u32) -> [u32; 8] {
    [
        slot,
        ((w - 1) & 3) << 30,
        ((w - 1) >> 2) | ((h - 1) << 14),
        0x9000_0FAC,
        0,
        0,
        0,
        0,
    ]
}

/// A raw V# record (RFC 0008 section 4): the base, stride 0, the size in
/// bytes, zero.
fn v_record(base: u64, bytes: u32) -> [u32; 8] {
    [base as u32, (base >> 32) as u32, bytes, 0, 0, 0, 0, 0]
}

pub(super) fn put(memory: &mut HashMap<u64, u32>, at: u64, words: &[u32]) {
    for (i, &word) in words.iter().enumerate() {
        memory.insert(at + 4 * i as u64, word);
    }
}

/// The two texels the V#s name: four floats each.
const TEXELS: [[f32; 4]; 2] = [[1.0, 0.0, 0.2, 1.0], [0.0, 0.6, 1.0, 0.8]];

/// The records of both heaps. Resource heap: 0 and 1 are the V#s of the two
/// texels, 2 and 3 are 4x4 sampled images in image slots 2 and 3, 4 is a 4x4
/// storage image in storage slot 5, 5 is never written, 6 is a 2x2 view
/// (extent in the record, not the image) of slot 3's image. Sampler heap:
/// sampler slots 1, 4 and 7, then a record that is never written.
fn records() -> HashMap<u64, u32> {
    let mut memory = HashMap::new();
    let at = |i: u64| RESOURCES + 32 * i;
    put(&mut memory, at(0), &v_record(DATA, 16));
    put(&mut memory, at(1), &v_record(DATA + 16, 16));
    put(&mut memory, at(2), &t_record(2, 4, 4));
    put(&mut memory, at(3), &t_record(3, 4, 4));
    put(&mut memory, at(4), &t_record(5, 4, 4));
    put(&mut memory, at(6), &t_record(3, 2, 2));
    put(&mut memory, SAMPLERS, &[1, 0, 0, 0]);
    put(&mut memory, SAMPLERS + 16, &[4, 0, 0, 0]);
    put(&mut memory, SAMPLERS + 32, &[7, 0, 0, 0]);
    for (i, texel) in TEXELS.iter().enumerate() {
        for (j, v) in texel.iter().enumerate() {
            memory.insert(DATA + 16 * i as u64 + 4 * j as u64, v.to_bits());
        }
    }
    memory
}

/// A 4x4 image whose texel `(x, y)` is `(x + 10 * y, k, y, x) / 256` as float
/// bits, so every texel of every image differs.
pub(super) fn image(k: u32) -> (u32, u32, Vec<[u32; 4]>) {
    let texels = (0..16u32)
        .map(|i| {
            let (x, y) = (i % 4, i / 4);
            [x + 10 * y, k, y, x].map(|v| (v as f32 / 256.0).to_bits())
        })
        .collect();
    (4, 4, texels)
}

/// The sentinel image of RFC 0005 section 4.5, read by a zero T#: one zero
/// texel.
pub(super) fn sentinel() -> (u32, u32, Vec<[u32; 4]>) {
    (1, 1, vec![[0; 4]])
}

fn sampled() -> HashMap<u32, (u32, u32, Vec<[u32; 4]>)> {
    HashMap::from([(0, sentinel()), (2, image(2)), (3, image(3))])
}

struct Output {
    out: [u32; 4],
    reads: Vec<(u32, u32, u32, u32)>,
    writes: Vec<(u32, u32, u32, [u32; 4])>,
}

/// The five root constants: `t` and `s` (or the V# index), the coordinate
/// (integers or float bits), and the output slot.
struct Call {
    t: u32,
    s: u32,
    c2: u32,
    c3: u32,
    slot: u32,
}

fn module(use_: Use, source: Source) -> Vec<u32> {
    let program = build(&words(use_, source), false);
    let (root, bindings) = match source {
        Source::Heap => (heap_root(), heap_bindings()),
        Source::Table { .. } => (table_root(), table_bindings()),
    };
    let module = emit_compute_root(&program, &no_io(), &root, &bindings, [1, 1, 1], 0)
        .unwrap_or_else(|e| panic!("{use_:?} through {source:?} translates: {e:?}"));
    // The table path's offsets are immediates in the module, so they are
    // part of the name; the heap path has none.
    let source_tag = match source {
        Source::Heap => "heap".to_string(),
        Source::Table { t, s } => format!("table{t}_{s}"),
    };
    dump_module(&format!("heap_image_{use_:?}_{source_tag}"), &module.words);
    module.words
}

fn run(module: &[u32], source: Source, call: &Call) -> Output {
    // The interpreter reads the block by member offset: each heap field is a
    // `uvec4`, a table range a `uvec2`, then the five constants, then the
    // output descriptor, a `uvec4` on a multiple of 4.
    let constants = [call.t, call.s, call.c2, call.c3, call.slot];
    let out = [OUT as u32, (OUT >> 32) as u32, 64, 0];
    let push: Vec<u32> = match source {
        Source::Heap => [
            &[
                RESOURCES as u32,
                (RESOURCES >> 32) as u32,
                RESOURCE_BYTES,
                0,
            ][..],
            &[SAMPLERS as u32, (SAMPLERS >> 32) as u32, SAMPLER_BYTES, 0],
            &constants,
            &[0, 0, 0],
            &out,
        ]
        .concat(),
        // The static sampler table's address is the block's last field.
        Source::Table { .. } => [
            &[RESOURCES as u32, (RESOURCES >> 32) as u32][..],
            &constants,
            &[0],
            &out,
            &[SAMPLERS as u32, (SAMPLERS >> 32) as u32],
        ]
        .concat(),
    };
    let mut env = root_interp::Env {
        push,
        memory: records(),
        sampled_2d: sampled(),
        ..Default::default()
    };
    root_interp::run(module, &mut env);
    let out = std::array::from_fn(|i| env.memory.get(&(OUT + 4 * i as u64)).copied().unwrap_or(0));
    Output {
        out,
        reads: env.sampled_reads,
        writes: env.writes_2d,
    }
}

/// The CPU model of the T# decode (RFC 0005 section 4.4) for a 2D load: the
/// slot is word 0, a coordinate outside the record's extent reads zero.
fn model_load(record: [u32; 8], x: u32, y: u32) -> [u32; 4] {
    let w = (((record[2] & 0x3FFF) << 2) | (record[1] >> 30)) + 1;
    let h = ((record[2] >> 14) & 0xFFFF) + 1;
    if x >= w || y >= h {
        return [0; 4];
    }
    match record[0] {
        0 => [0; 4],
        slot => sampled()[&slot].2[(y * 4 + x) as usize],
    }
}

fn record_at(index: u64) -> [u32; 8] {
    std::array::from_fn(|i| {
        records()
            .get(&(RESOURCES + 32 * index + 4 * i as u64))
            .copied()
            .unwrap_or(0)
    })
}

#[test]
fn a_heap_loaded_t_and_s_decode_as_a_tables_do() {
    let load_heap = module(Use::Load, Source::Heap);
    let sample_heap = module(Use::Sample, Source::Heap);
    let uv = |x: u32, y: u32| ((x as f32 + 0.5) / 4.0, (y as f32 + 0.5) / 4.0);

    // Loads: records 2, 3 and 6 (a 2x2 extent over a 4x4 image), each at
    // coordinates inside and outside the record's extent, against the model
    // and against the table path reading the same bytes.
    for index in [2u32, 3, 6] {
        let record = record_at(u64::from(index));
        for (x, y) in [(0, 0), (1, 1), (3, 2), (2, 3), (3, 3), (4, 0), (0, 4)] {
            let call = Call {
                t: index,
                s: 0,
                c2: x,
                c3: y,
                slot: 0,
            };
            let heap = run(&load_heap, Source::Heap, &call);
            assert_eq!(
                heap.out,
                model_load(record, x, y),
                "load record {index} at ({x}, {y})"
            );
            let source = Source::Table {
                t: 32 * index,
                s: 0,
            };
            let table = run(&module(Use::Load, source), source, &call);
            assert_eq!(
                heap.out, table.out,
                "heap and table load, record {index} at ({x}, {y})"
            );
        }
    }

    // Samples: image slot and sampler slot are the records' word 0; the
    // texel the point sample reads is the one under the coordinate.
    for (t, s, slot_t, slot_s) in [
        (2u32, 0u32, 2u32, 1u32),
        (3, 1, 3, 4),
        (2, 2, 2, 7),
        (3, 2, 3, 7),
    ] {
        for (x, y) in [(0, 0), (3, 1), (2, 3)] {
            let (u, v) = uv(x, y);
            let call = Call {
                t,
                s,
                c2: u.to_bits(),
                c3: v.to_bits(),
                slot: 0,
            };
            let heap = run(&sample_heap, Source::Heap, &call);
            assert_eq!(
                heap.reads,
                [(slot_t, slot_s, x, y)],
                "sample ({t}, {s}) at ({x}, {y})"
            );
            assert_eq!(heap.out, sampled()[&slot_t].2[(y * 4 + x) as usize]);
            let source = Source::Table {
                t: 32 * t,
                s: 16 * s,
            };
            let table = run(&module(Use::Sample, source), source, &call);
            assert_eq!(
                heap.out, table.out,
                "heap and table sample ({t}, {s}) at ({x}, {y})"
            );
            assert_eq!(heap.reads, table.reads);
        }
    }
}

#[test]
fn an_unwritten_or_out_of_range_heap_index_reads_slot_zero() {
    let load = module(Use::Load, Source::Heap);
    let sample = module(Use::Sample, Source::Heap);
    // Record 5 is unwritten, 7 is one past the heap, and `0x07FF_FFFF` is a
    // byte offset of about 4 GiB (in space and unmapped on a device).
    for index in [5u32, 7, 100, 0x07FF_FFFF] {
        for (x, y) in [(0, 0), (1, 0), (0, 1), (3, 3)] {
            let call = Call {
                t: index,
                s: 0,
                c2: x,
                c3: y,
                slot: 0,
            };
            let got = run(&load, Source::Heap, &call);
            assert_eq!(got.out, [0; 4], "load index {index:#x} at ({x}, {y})");
        }
    }
    // A zero T# and a zero S#: slot 0 of both arrays, whatever the coordinate.
    // The sampler heap's record 3 is unwritten, 4 is one past it.
    let past = 0x07FF_FFFF;
    for (t, s) in [
        (5u32, 3u32),
        (7, 4),
        (past, past),
        (2, 3),
        (2, 4),
        (2, past),
        (5, 0),
    ] {
        let call = Call {
            t,
            s,
            c2: 0.625f32.to_bits(),
            c3: 0.125f32.to_bits(),
            slot: 0,
        };
        let got = run(&sample, Source::Heap, &call);
        let image = if t == 2 { 2 } else { 0 };
        if image == 0 {
            // A zero T# is the sentinel image, which is zero: the sample returns
            // zero (the emitter's null guard reads no array element for it).
            assert_eq!(got.out, [0; 4], "sample ({t:#x}, {s:#x}) of a zero T#");
        } else {
            // A real image through a zero S# is sampler slot 0, the point/clamp
            // sampler, not a skipped sample: the image is read at the texel
            // under the coordinate (0.625, 0.125) -> (2, 0).
            assert_eq!(got.reads, [(2, 0, 2, 0)], "sample ({t:#x}, {s:#x})");
            assert_eq!(got.out, sampled()[&2].2[2]);
        }
    }
}

#[test]
fn a_heap_loaded_storage_t_stores_the_texel_of_a_heap_loaded_v() {
    let store = module(Use::Store, Source::Heap);
    let texel = |i: usize| TEXELS[i].map(f32::to_bits);
    // Record 4 is the storage T# (storage slot 5), records 0 and 1 the V#s: the
    // write lands in slot 5 at the coordinate with the texel the V# names.
    for (v, at) in [(0u32, (2u32, 1u32)), (1, (3, 0))] {
        let call = Call {
            t: 4,
            s: v,
            c2: at.0,
            c3: at.1,
            slot: 0,
        };
        let got = run(&store, Source::Heap, &call);
        assert_eq!(got.writes, [(5, at.0, at.1, texel(v as usize))]);
    }
    // A zero V# (record 5, past the heap, far past it) has size 0, so its
    // buffer read is zero and the store writes a zero texel.
    for v in [5u32, 7, 0x07FF_FFFF] {
        let call = Call {
            t: 4,
            s: v,
            c2: 1,
            c3: 3,
            slot: 0,
        };
        let got = run(&store, Source::Heap, &call);
        assert_eq!(got.writes, [(5, 1, 3, [0; 4])], "V# index {v:#x}");
    }
    // Records that are unwritten, past the heap, or far past it are zero T#s:
    // slot 0 is never written.
    for index in [5u32, 7, 0x07FF_FFFF] {
        let call = Call {
            t: index,
            s: 0,
            c2: 2,
            c3: 1,
            slot: 0,
        };
        let got = run(&store, Source::Heap, &call);
        assert!(
            got.writes.is_empty(),
            "index {index:#x} wrote {:?}",
            got.writes
        );
    }
}

#[test]
fn an_image_under_a_narrowed_exec_translates_with_a_uniform_heap_descriptor() {
    // A one-lane body around a heap-loaded T#: the descriptor is a scalar load
    // from a root value and a root constant, so every lane reads the record
    // the active lane does and G3 accepts it (RFC 0013 section 11.4; the
    // values are `heap_waterfall.rs`'s). A descriptor dword that is a lane
    // mask is still refused, there and in `image.rs`.
    let mut w = vec![
        s_mov_const(9, 128),
        s_lshl(7, 16, 5),
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
    ];
    w.extend(s_load_soffset(3, 24, 8, 7));
    w.extend(mimg(IMAGE_LOAD, 4, 2, 24, 0));
    w.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    w.push(0xBF81_0000);
    let program = build(&w, false);
    let io = thread_id_io(&program);
    let root = RootBlock::layout(
        &[RootShape::Heap(HeapKind::Resource), RootShape::Constants(5)],
        false,
    )
    .expect("layout");
    let mut bindings = vec![(8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 }))];
    bindings.extend((0..5).map(|d| (16 + d as u8, SgprBinding::Constant { field: 1, dword: d })));
    emit_compute_root(&program, &io, &root, &bindings, [32, 1, 1], 0)
        .expect("a uniform heap descriptor under a narrowed EXEC");
}

#[test]
fn masked_compute_heap_sample_matches_texsample_heap_demo() {
    // Mirrors `bin/texsample/heap.rs`'s `masked_sample_words()`:
    // `[4, 1, 1]`, lanes 0..2 active sampling heap T#/S#, lanes 2..4 keep
    // `0xDEAD_0004..0xDEAD_0007`.
    let mut w = vec![
        s_mov_const(9, 128),
        s_mov_const(11, 128),
        s_lshl(7, 16, 5),
    ];
    w.extend(s_load_soffset(3, 24, 8, 7));
    w.push(s_lshl(6, 17, 4));
    w.extend(s_load_soffset(2, 32, 10, 6));
    w.push(v_mov_sgpr(2, 18));
    w.push(v_mov_sgpr(3, 19));
    for k in 4..8u32 {
        w.extend([0x7E00_02FF | (k << 17), 0xDEAD_0000 | k]);
    }
    w.extend([
        0xBE82_047E, // s_mov_b64 s[2:3], exec
        0x7DA8_0082, // v_cmpx_gt_u32 exec, 2, v0 (lanes 0..2 active)
    ]);
    w.extend(mimg(IMAGE_SAMPLE, 4, 2, 24, 32));
    w.extend([
        0xBEFE_0402, // s_mov_b64 exec, s[2:3]
        0x4A02_0014, // v_add_nc_u32 v1, s20, v0
        0x3402_0284, // v_lshlrev_b32 v1, 4, v1
    ]);
    w.extend(mubuf_word(BUFFER_STORE_DWORDX4, 4, 1, 40, 0, true));
    w.push(0xBF81_0000);

    let program = build(&w, false);
    let io = thread_id_io(&program);
    let module = emit_compute_root(&program, &io, &heap_root(), &heap_bindings(), [4, 1, 1], 0)
        .expect("masked compute heap sample");
    dump_module("heap_image_masked_sample_demo", &module.words);

    let mut memory: std::collections::BTreeMap<u64, u32> = records().into_iter().collect();
    let mut images = WaveImages::default();
    for (&k, v) in &sampled() {
        images.sampled_2d.insert(k, v.clone());
    }
    let push = vec![
        RESOURCES as u32,
        (RESOURCES >> 32) as u32,
        RESOURCE_BYTES,
        0,
        SAMPLERS as u32,
        (SAMPLERS >> 32) as u32,
        SAMPLER_BYTES,
        0,
        2, // T# 2 -> slot 2
        1, // S# 1 -> slot 4
        (2.5f32 / 4.0).to_bits(),
        (1.5f32 / 4.0).to_bits(),
        0, // out slot 0
        OUT as u32,
        (OUT >> 32) as u32,
        256,
        0,
    ];
    eval_spirv_wave_images(&module.words, &push, 4, &mut memory, &mut images);
    let want = image(2).2[1 * 4 + 2];
    for lane in 0..4usize {
        let base = OUT + (lane as u64) * 16;
        let got = [
            memory[&base],
            memory[&(base + 4)],
            memory[&(base + 8)],
            memory[&(base + 12)],
        ];
        if lane < 2 {
            assert_eq!(got, want, "active lane {lane}");
        } else {
            assert_eq!(
                got,
                [0xDEAD_0004, 0xDEAD_0005, 0xDEAD_0006, 0xDEAD_0007],
                "inactive lane {lane}"
            );
        }
    }
}
