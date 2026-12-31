//! RFC 0013 G3: an image instruction under a narrowed EXEC is translated when
//! every dword of its descriptor is wave-uniform (section 11.4), which is what
//! a waterfall loop around a non-uniform heap index needs.
//!
//! The checks are values. Each program runs on the lockstep wave interpreter
//! (`eval_spirv_wave_images`, which has the sampled-image array and records
//! every fetch per lane) against hand-written heap records, and what each lane
//! stored is compared with a CPU model of RFC 0005 section 4.4 written apart
//! from the emitter. Refusals are asserted by name.
//!
//! `bin/texload/waterfall.rs` runs the load program on a device; change both.

use super::heap_image::{
    BUFFER_STORE_DWORDX4, IMAGE_LOAD, IMAGE_SAMPLE, image, mimg, s_lshl, sentinel, t_record,
};
use super::root::{s_load_soffset, s_mov_const, v_mov_const};
use super::*;
use crate::spirv::{HeapBinding, HeapKind};
use std::collections::BTreeMap;

const HEAP: u64 = 0x0000_0001_0000_1000;
const SAMPLERS: u64 = 0x0000_0002_0000_2000;
const OUT: u64 = 0x0000_0004_0000_4000;
/// Six 32-byte records; indices 6 and 7 are past the heap.
const RECORDS: u64 = 6;
/// The image slot record `i` names.
const fn slot_of(i: u64) -> u32 {
    10 + i as u32
}

/// `image_sample_lz`, the explicit-LOD form.
const IMAGE_SAMPLE_LZ: u32 = 0x27;
/// `v_cmpx_eq_u32 s6, v1`: EXEC = EXEC & (s6 == v1).
const V_CMPX_EQ_S6_V1: u32 = 0x7DA4_0206;
/// `v_cmpx_eq_u32 0, v0`: only lane 0 stays active.
const V_CMPX_EQ_0_V0: u32 = 0x7DA4_0080;
const V_READFIRSTLANE_S6_V1: u32 = 0x7E0C_0501;
const S_MOV_B64_S2_EXEC: u32 = 0xBE82_047E;
const S_MOV_B64_S4_EXEC: u32 = 0xBE84_047E;
const S_MOV_B64_EXEC_S2: u32 = 0xBEFE_0402;
const S_ANDN2_WREXEC_B32_S4_S4: u32 = 0xBE84_4704;
const S_ANDN2_WREXEC_B64_S4_S4: u32 = 0xBE84_3A04;
const S_ANDN1_WREXEC_B32_S4_S4: u32 = 0xBE84_4604;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Exit {
    ExecNz,
    /// The loop of the ISA text: `SCC = (EXEC != 0)`, `s_cbranch_scc1`.
    Scc1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fetch {
    Load,
    /// `image_sample_lz` through an S# read from the sampler heap by a
    /// uniform root-constant index: the sampler is not the waterfall's.
    SampleLz,
    /// `image_sample` with no LOD operand, which stays refused.
    SampleImplicit,
}

/// The waterfall of RFC 0013 section 15 (the shape the census measured):
///
/// ```text
///   v1 = lane & 7                              ; the heap index
///   v2 = lane & 3 (a float for a sample)       ; x
///   v3 = lane >> 2                             ; y
///   s[2:3] = exec ; s[4:5] = exec              ; saved and remaining lanes
/// loop:
///   v_readfirstlane_b32 s6, v1
///   v_cmpx_eq_u32 s6, v1                       ; the lanes with that index
///   s_lshl_b32 s7, s6, 5
///   s_load_dwordx8 s[24:31], s[8:9], s7        ; the record, uniform now
///   image_load v[4:7], v[2:3], s[24:31]
///   s_andn2_wrexec_b{32,64} s4, s4             ; EXEC = remaining & ~served
///   s_cbranch_execnz loop                      ; (or s_cbranch_scc1)
///   s_mov_b64 exec, s[2:3]
///   buffer_store_dwordx4 v[4:7], v8, s[40:43] offen
/// ```
fn waterfall_words(wave64: bool, fetch: Fetch, exit: Exit) -> Vec<u32> {
    let mut w = vec![
        s_mov_const(9, 128), // the heap pointer's high dword
        s_mov_const(11, 128),
        0x3602_0087, // v_and_b32 v1, 7, v0
        0x3410_0084, // v_lshlrev_b32 v8, 4, v0
        0x2C06_0082, // v_lshrrev_b32 v3, 2, v0
        0x3604_0083, // v_and_b32 v2, 3, v0
    ];
    if fetch != Fetch::Load {
        w.push(0x7E12_0D02); // v_cvt_f32_u32 v9, v2
        w.push(0x7E06_0D03); // v_cvt_f32_u32 v3, v3
        w.push(0x1004_12F0); // v_mul_f32 v2, 0.5, v9
        w.push(0x1006_06F0); // v_mul_f32 v3, 0.5, v3
        // The sampler: heap index root constant 0 (s16).
        w.push(s_lshl(12, 16, 4));
        w.extend(s_load_soffset(2, 32, 10, 12));
    }
    for k in 4..8 {
        w.extend([0x7E00_02FF | (k << 17), 0xDEAD_0000 | k]); // v_mov_b32 vk, lit
    }
    w.extend([S_MOV_B64_S2_EXEC, S_MOV_B64_S4_EXEC]);
    let top = w.len();
    w.push(V_READFIRSTLANE_S6_V1);
    w.push(V_CMPX_EQ_S6_V1);
    w.push(s_lshl(7, 6, 5));
    w.extend(s_load_soffset(3, 24, 8, 7));
    match fetch {
        Fetch::Load => w.extend(mimg(IMAGE_LOAD, 4, 2, 24, 0)),
        Fetch::SampleLz => w.extend(mimg(IMAGE_SAMPLE_LZ, 4, 2, 24, 32)),
        Fetch::SampleImplicit => w.extend(mimg(IMAGE_SAMPLE, 4, 2, 24, 32)),
    }
    w.push(if wave64 {
        S_ANDN2_WREXEC_B64_S4_S4
    } else {
        S_ANDN2_WREXEC_B32_S4_S4
    });
    let here = w.len();
    let back = (top as i32 - (here as i32 + 1)) as u16 as u32;
    w.push(match exit {
        Exit::ExecNz => 0xBF89_0000 | back,
        Exit::Scc1 => 0xBF85_0000 | back, // s_cbranch_scc1
    });
    w.push(S_MOV_B64_EXEC_S2);
    w.extend(mubuf_word(BUFFER_STORE_DWORDX4, 4, 8, 40, 0, true));
    w.push(0xBF81_0000);
    w
}

fn root(sampler: bool) -> RootBlock {
    let mut shapes = vec![RootShape::Heap(HeapKind::Resource)];
    if sampler {
        shapes.push(RootShape::Heap(HeapKind::Sampler));
        shapes.push(RootShape::Constants(1));
    }
    shapes.push(RootShape::Descriptor);
    RootBlock::layout(&shapes, false).expect("layout")
}

fn bindings(sampler: bool) -> Vec<(u8, SgprBinding)> {
    let mut b = vec![(8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 }))];
    let out = if sampler {
        b.push((10, SgprBinding::Heap(HeapBinding::Ptr32 { field: 1 })));
        b.push((16, SgprBinding::Constant { field: 2, dword: 0 }));
        3
    } else {
        1
    };
    b.extend((0..4).map(|d| {
        (
            40 + d as u8,
            SgprBinding::Descriptor {
                field: out,
                dword: d,
            },
        )
    }));
    b
}

fn module(
    words: &[u32],
    wave64: bool,
    sampler: bool,
    lanes: u32,
) -> Result<SpirvModule, ShaderError> {
    let program = build(words, wave64);
    let io = thread_id_io(&program);
    let module = emit_compute_root(
        &program,
        &io,
        &root(sampler),
        &bindings(sampler),
        [lanes, 1, 1],
        0,
    )?;
    // Every accepted shape is validated with `spirv-val` when
    // `GANTRY_SPV_DIR` is set; the name keys the program and its width.
    let key = words
        .iter()
        .fold(0u32, |h, w| h.rotate_left(5) ^ w.wrapping_mul(0x9E37_79B1));
    dump_module(
        &format!(
            "heap_waterfall_w{}_{lanes}_{key:08x}",
            if wave64 { 64 } else { 32 }
        ),
        &module.words,
    );
    Ok(module)
}

fn put(memory: &mut BTreeMap<u64, u32>, at: u64, words: &[u32]) {
    for (i, &word) in words.iter().enumerate() {
        memory.insert(at + 4 * i as u64, word);
    }
}

/// Six T# records (images 10..16), a zero record 6 and nothing at 7; one
/// sampler record per slot 1..4.
fn heap_memory() -> BTreeMap<u64, u32> {
    let mut memory = BTreeMap::new();
    for i in 0..RECORDS {
        put(&mut memory, HEAP + 32 * i, &t_record(slot_of(i), 4, 4));
    }
    // A decoy past the heap, which must never be read.
    put(
        &mut memory,
        HEAP + 32 * RECORDS,
        &t_record(slot_of(0), 4, 4),
    );
    put(&mut memory, HEAP + 32 * 7, &t_record(slot_of(1), 4, 4));
    for s in 0..4u64 {
        put(&mut memory, SAMPLERS + 16 * s, &[s as u32 + 1, 0, 0, 0]);
    }
    memory
}

fn images() -> WaveImages {
    let mut sampled_2d = HashMap::from([(0, sentinel())]);
    for i in 0..RECORDS {
        sampled_2d.insert(slot_of(i), image(slot_of(i)));
    }
    WaveImages {
        sampled_2d,
        ..Default::default()
    }
}

fn push(sampler: bool, sampler_index: u32) -> Vec<u32> {
    let mut p = vec![HEAP as u32, (HEAP >> 32) as u32, (32 * RECORDS) as u32, 0];
    if sampler {
        p.extend([SAMPLERS as u32, (SAMPLERS >> 32) as u32, 4 * 16, 0]);
        // `eval_spirv_wave` reads the block's members one after another and
        // ignores their `Offset`s, so the padding before the descriptor is
        // left out.
        p.push(sampler_index);
    }
    p.extend([OUT as u32, (OUT >> 32) as u32, 4096, 0]);
    p
}

/// The T# model of RFC 0005 section 4.4 for a 4x4 image: a coordinate inside
/// the extent reads its texel, outside reads zero; a record past the heap is a
/// zero record, slot 0's one zero texel.
fn model_load(index: u64, x: u32, y: u32) -> [u32; 4] {
    if index >= RECORDS || x >= 4 || y >= 4 {
        return [0; 4];
    }
    image(slot_of(index)).2[(y * 4 + x) as usize]
}

fn lane_texel(memory: &BTreeMap<u64, u32>, lane: u64) -> [u32; 4] {
    std::array::from_fn(|c| {
        *memory
            .get(&(OUT + 16 * lane + 4 * c as u64))
            .unwrap_or_else(|| panic!("lane {lane} stored nothing"))
    })
}

fn run_waterfall(
    words: &[u32],
    wave64: bool,
    lanes: usize,
    fetch: Fetch,
    exit: Exit,
) -> (WaveImages, Vec<[u32; 4]>) {
    let sampler = fetch != Fetch::Load;
    let m = module(words, wave64, sampler, lanes as u32).expect("the waterfall translates");
    assert_eq!(m.required_subgroup_size, Some(if wave64 { 64 } else { 32 }));
    dump_module(
        &format!("heap_waterfall_{fetch:?}_{wave64}_{exit:?}_{lanes}"),
        &m.words,
    );
    let mut memory = heap_memory();
    let mut images = images();
    eval_spirv_wave_images(&m.words, &push(sampler, 2), lanes, &mut memory, &mut images);
    let texels = (0..lanes as u64).map(|l| lane_texel(&memory, l)).collect();
    (images, texels)
}

fn check_load(wave64: bool, lanes: usize, exit: Exit) {
    let words = waterfall_words(wave64, Fetch::Load, exit);
    let (images, texels) = run_waterfall(&words, wave64, lanes, Fetch::Load, exit);
    for lane in 0..lanes as u32 {
        let (index, x, y) = (u64::from(lane & 7), lane & 3, lane >> 2);
        assert_eq!(
            texels[lane as usize],
            model_load(index, x, y),
            "lane {lane} (heap index {index}, texel {x},{y})"
        );
        // Every lane with an in-heap record fetched its own record's image;
        // out-of-heap records (slot 0) return zero without fetching.
        if index < RECORDS {
            assert!(
                images
                    .fetches
                    .iter()
                    .any(|&(l, slot, ..)| l == lane as usize && slot == slot_of(index)),
                "lane {lane} never fetched from its own image"
            );
        }
    }
    // Only in-heap records (slots 10..16) are ever fetched; slot 0 is guarded.
    assert!(
        images
            .fetches
            .iter()
            .all(|&(_, slot, ..)| (10..16).contains(&slot))
    );
}

#[test]
fn a_waterfall_around_image_load_reads_each_lanes_own_record_wave32() {
    check_load(false, 32, Exit::ExecNz);
}

#[test]
fn a_waterfall_around_image_load_reads_each_lanes_own_record_wave64() {
    check_load(true, 64, Exit::ExecNz);
}

#[test]
fn the_isa_form_with_scc_exits_the_same_waterfall() {
    check_load(false, 32, Exit::Scc1);
    check_load(true, 64, Exit::Scc1);
}

#[test]
fn a_waterfall_around_an_explicit_lod_sample_reads_each_lanes_own_record() {
    for (wave64, lanes) in [(false, 32usize), (true, 64)] {
        let words = waterfall_words(wave64, Fetch::SampleLz, Exit::ExecNz);
        let (images, texels) = run_waterfall(&words, wave64, lanes, Fetch::SampleLz, Exit::ExecNz);
        for lane in 0..lanes as u32 {
            let index = u64::from(lane & 7);
            // u = (lane & 3) / 2, v = (lane >> 2) / 2 on a 4x4 image, nearest.
            let (u, v) = ((lane & 3) as f32 * 0.5, (lane >> 2) as f32 * 0.5);
            let (x, y) = (
                ((u * 4.0).floor() as i32).clamp(0, 3) as u32,
                ((v * 4.0).floor() as i32).clamp(0, 3) as u32,
            );
            let want = if index < RECORDS {
                image(slot_of(index)).2[(y * 4 + x) as usize]
            } else {
                [0; 4]
            };
            assert_eq!(
                texels[lane as usize], want,
                "lane {lane} (heap index {index})"
            );
            // The S# is record 2 of the sampler heap: sampler slot 3.
            assert!(
                images
                    .samples
                    .iter()
                    .any(|&(l, _, sampler, ..)| l == lane as usize && sampler == 3),
                "lane {lane} did not sample through the loaded S#"
            );
        }
    }
}

#[test]
fn masked_off_lanes_keep_their_old_value_and_clamp_their_coordinates() {
    // Only lane 0 stays active; the descriptor is record 1, uniform. Every
    // other lane's coordinate is far outside the image, yet nothing outside
    // the extent is fetched, and its destination registers are untouched.
    let mut w = vec![
        s_mov_const(9, 128),
        s_mov_const(7, 160), // s7 = 32: record 1
        0x3410_0084,         // v_lshlrev_b32 v8, 4, v0
        0x3404_0084,         // v_lshlrev_b32 v2, 4, v0 (x = 16 * lane)
        v_mov_const(3, 128), // v3 = 0
    ];
    for k in 4..8 {
        w.extend([0x7E00_02FF | (k << 17), 0xDEAD_0000 | k]);
    }
    w.extend([S_MOV_B64_S2_EXEC, V_CMPX_EQ_0_V0]);
    w.extend(s_load_soffset(3, 24, 8, 7));
    w.extend(mimg(IMAGE_LOAD, 4, 2, 24, 0));
    w.push(S_MOV_B64_EXEC_S2);
    w.extend(mubuf_word(BUFFER_STORE_DWORDX4, 4, 8, 40, 0, true));
    w.push(0xBF81_0000);
    let m = module(&w, false, false, 32).expect("one active lane translates");
    let mut memory = heap_memory();
    let mut images = images();
    eval_spirv_wave_images(&m.words, &push(false, 0), 32, &mut memory, &mut images);
    assert_eq!(lane_texel(&memory, 0), model_load(1, 0, 0));
    for lane in 1..32 {
        assert_eq!(
            lane_texel(&memory, lane),
            [0xDEAD_0004, 0xDEAD_0005, 0xDEAD_0006, 0xDEAD_0007],
            "lane {lane} kept its value"
        );
    }
    // The extent select, not the fetch, zeroes an outside coordinate, so the
    // fetch of every lane (active or not) stayed inside the 4x4 image.
    assert!(
        images
            .fetches
            .iter()
            .all(|&(_, slot, x, y)| slot == slot_of(1) && x < 4 && y < 4)
    );
}

#[test]
fn andn1_and_andn2_write_the_new_mask_to_exec_and_the_destination() {
    // s4 = lanes 0..15 (a compare's mask). With EXEC narrowed to lanes 0..23,
    // `andn1` leaves ~s4 & EXEC, lanes 16..23; with EXEC at lanes 0..7,
    // `andn2` leaves s4 & ~EXEC, lanes 8..15. The store under the new EXEC
    // shows which lanes ran.
    for (name, narrow, retire, ran) in [
        ("andn1", 0x7DA8_0098, S_ANDN1_WREXEC_B32_S4_S4, 16..24u64),
        ("andn2", 0x7DA8_0088, S_ANDN2_WREXEC_B32_S4_S4, 8..16u64),
    ] {
        let mut w = vec![
            0x3410_0084, // v_lshlrev_b32 v8, 4, v0
            0x7E0A_02FF, // v_mov_b32 v5, 0x12345678
            0x1234_5678,
            0x7D88_0090, // v_cmp_gt_u32 vcc, 16, v0: lanes 0..15
            0xBE84_046A, // s_mov_b64 s[4:5], vcc
            S_MOV_B64_S2_EXEC,
            narrow, // v_cmpx_gt_u32 exec, N, v0: lanes 0..N
            retire,
        ];
        w.extend(mubuf_word(0x1C, 5, 8, 40, 0, true)); // buffer_store_dword v5
        w.push(S_MOV_B64_EXEC_S2);
        w.push(0xBF81_0000);
        let m = module(&w, false, false, 32).expect("the wrexec form translates");
        let mut memory = BTreeMap::new();
        let mut images = images();
        eval_spirv_wave_images(&m.words, &push(false, 0), 32, &mut memory, &mut images);
        for lane in 0..32u64 {
            assert_eq!(
                memory.get(&(OUT + 16 * lane)).copied(),
                ran.contains(&lane).then_some(0x1234_5678),
                "{name}: lane {lane}"
            );
        }
    }
}

#[test]
fn a_lane_mask_in_a_descriptor_keeps_the_masked_image_refusal() {
    // The saved mask `s_and_saveexec_b64 s[12:13]` lands inside the T#
    // s[8:15]: a descriptor dword that differs per lane is not uniform.
    let program = build(
        &[
            0x7E08_0280, // v_mov_b32 v4, 0
            0x7E0A_0280, // v_mov_b32 v5, 0
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xF000_0F08, // image_load v[6:9], v[4:5], s[8:15] dmask:0xf dim:2D
            0x0002_0604,
            0xBF81_0000,
        ],
        false,
    );
    let error = emit_compute(&program, &no_io(), 16, [1, 1, 1]).unwrap_err();
    assert!(matches!(
        error,
        ShaderError::Unsupported {
            what: "masked image load",
            ..
        }
    ));
}

#[test]
fn a_waterfall_around_compute_image_sample_translates_and_lane_mask_refuses() {
    for (wave64, lanes) in [(false, 32usize), (true, 64)] {
        let words = waterfall_words(wave64, Fetch::SampleImplicit, Exit::ExecNz);
        let (images, texels) =
            run_waterfall(&words, wave64, lanes, Fetch::SampleImplicit, Exit::ExecNz);
        for lane in 0..lanes as u32 {
            let index = u64::from(lane & 7);
            let (u, v) = ((lane & 3) as f32 * 0.5, (lane >> 2) as f32 * 0.5);
            let (x, y) = (
                ((u * 4.0).floor() as i32).clamp(0, 3) as u32,
                ((v * 4.0).floor() as i32).clamp(0, 3) as u32,
            );
            let want = if index < RECORDS {
                image(slot_of(index)).2[(y * 4 + x) as usize]
            } else {
                [0; 4]
            };
            assert_eq!(
                texels[lane as usize], want,
                "lane {lane} (heap index {index}, wave64={wave64})"
            );
            assert!(
                images
                    .samples
                    .iter()
                    .any(|&(l, _, sampler, ..)| l == lane as usize && sampler == 3),
                "lane {lane} did not sample through the loaded S#"
            );
        }
    }

    // Mandatory refusal: lane-varying Ty::Bool mask in T# or S# under narrowed EXEC
    // on Compute `image_sample` stays refused as `"masked image sample"`.
    let mut bad = waterfall_words(false, Fetch::SampleImplicit, Exit::ExecNz);
    let at = bad
        .iter()
        .position(|&w| w == (0xF000_0000 | (IMAGE_SAMPLE << 18) | (0xF << 8) | (1 << 3)))
        .expect("image_sample");
    bad.insert(at, 0xBE98_047E); // s_mov_b64 s[24:25], exec (after s_load, lands in T#)
    let err = module(&bad, false, true, 32).unwrap_err();
    assert_eq!(
        err,
        ShaderError::Unsupported {
            offset: error_offset(&err),
            what: "masked image sample"
        }
    );
}

#[test]
fn resinfo_ff1_readlane_waterfall_runs_wave32_and_wave64() {
    // Mirrors `bin/texload/waterfall.rs`'s `resinfo_waterfall_words`:
    // `s_ff1_i32_b64` + `v_readlane_b32` + `v_cmpx_eq_u32` + `image_get_resinfo`.
    let resinfo_words = |wave64: bool| {
        let mut w = vec![
            s_mov_const(9, 128),
            0x3602_0087, // v_and_b32 v1, 7, v0
            0x3604_0081, // v_and_b32 v2, 1, v0 (mip = lane & 1)
            0x3410_0084, // v_lshlrev_b32 v8, 4, v0
        ];
        for k in 4..8 {
            w.extend([0x7E00_02FF | (k << 17), 0xDEAD_0000 | k]);
        }
        w.extend([S_MOV_B64_S2_EXEC, S_MOV_B64_S4_EXEC]);
        let top = w.len();
        w.push(0xBE86_147E); // s_ff1_i32_b64 s6, exec
        w.extend([0xD760_0006, 0x0000_0D01]); // v_readlane_b32 s6, v1, s6
        w.push(V_CMPX_EQ_S6_V1);
        w.push(s_lshl(7, 6, 5));
        w.extend(s_load_soffset(3, 24, 8, 7));
        w.extend([
            0xF038_0F08, // image_get_resinfo v[4:7], v2, s[24:31] dmask:0xf dim:2D
            0x0006_0402,
        ]);
        w.push(if wave64 {
            S_ANDN2_WREXEC_B64_S4_S4
        } else {
            S_ANDN2_WREXEC_B32_S4_S4
        });
        let here = w.len();
        let back = (top as i32 - (here as i32 + 1)) as u16 as u32;
        w.push(0xBF89_0000 | back); // s_cbranch_execnz top
        w.push(S_MOV_B64_EXEC_S2);
        w.extend(mubuf_word(BUFFER_STORE_DWORDX4, 4, 8, 40, 0, true));
        w.push(0xBF81_0000);
        w
    };

    // 4 multi-mip textures in slots 0..3; slots 4..5 unwritten; 6..7 past heap.
    let dims = [(4u32, 2u32, 1u32), (8, 4, 2), (12, 6, 3), (16, 8, 1)];
    let mut mem_template = BTreeMap::new();
    for (i, &(w, h, _)) in dims.iter().enumerate() {
        put(&mut mem_template, HEAP + 32 * i as u64, &t_record(slot_of(i as u64), w, h));
    }
    // Decoys past the 6-record heap.
    put(&mut mem_template, HEAP + 32 * RECORDS, &t_record(slot_of(0), 99, 99));

    let mut images = WaveImages::default();
    images.sampled_2d.insert(0, sentinel());
    for (i, &(w, h, mips)) in dims.iter().enumerate() {
        let slot = slot_of(i as u64);
        images.sampled_2d.insert(slot, (w, h, Vec::new()));
        images.mip_levels.insert(slot, mips);
    }

    for (wave64, lanes) in [(false, 32usize), (true, 64)] {
        let words = resinfo_words(wave64);
        let m = module(&words, wave64, false, lanes as u32)
            .unwrap_or_else(|e| panic!("resinfo waterfall wave64={wave64}: {e:?}"));
        dump_module(&format!("resinfo_ff1_waterfall_w{}", if wave64 { 64 } else { 32 }), &m.words);
        let mut memory = mem_template.clone();
        eval_spirv_wave_images(&m.words, &push(false, 0), lanes, &mut memory, &mut images);
        for lane in 0..lanes as u32 {
            let (index, mip) = (lane & 7, lane & 1);
            let want = if let Some(&(w, h, levels)) = dims.get(index as usize) {
                if mip < levels {
                    [(w >> mip).max(1), (h >> mip).max(1), 0, levels]
                } else {
                    [0, 0, 0, levels]
                }
            } else {
                [0, 0, 0, 0]
            };
            assert_eq!(
                lane_texel(&memory, u64::from(lane)),
                want,
                "resinfo waterfall wave64={wave64} lane {lane} index {index} mip {mip}"
            );
        }
    }

    // Mandatory refusal: lane-varying Ty::Bool mask in T# on image_get_resinfo -> "masked image load".
    let mut bad = resinfo_words(false);
    let at = bad
        .iter()
        .position(|&w| w == 0xF038_0F08)
        .expect("resinfo");
    bad.insert(at, 0xBE98_047E); // s_mov_b64 s[24:25], exec (after s_load)
    let err = module(&bad, false, false, 32).unwrap_err();
    assert_eq!(
        err,
        ShaderError::Unsupported {
            offset: error_offset(&err),
            what: "masked image load"
        }
    );
}

#[test]
fn scc_cselect_and_mask_reductions_keep_descriptor_loads_uniform() {
    // `s_and_saveexec_b64` -> `Reg::Scc` -> `s_cselect_b32` + `s_bcnt1_i32_b64` /
    // `s_flbit_i32_b64` / `s_and_b32` ballot feeding a uniform T# under narrowed EXEC.
    let mut w = vec![
        s_mov_const(9, 128),
        0x3410_0084,         // v_lshlrev_b32 v8, 4, v0
        v_mov_const(2, 128), // v2 = 0 (x / mip)
        v_mov_const(3, 128), // v3 = 0 (y)
    ];
    for k in 4..8 {
        w.extend([0x7E00_02FF | (k << 17), 0xDEAD_0000 | k]);
    }
    w.extend([
        0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0 (lanes 0..7 -> SCC = 1)
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc (sets SCC, writes mask s[12:13])
        // `s_cselect_b32 s6, 32, 64` (literal 32 = record 1, 64 = record 2)
        0x8506_80FF, // s_cselect_b32 s6, literal, 0
        32,
        0xBE87_107E, // s_bcnt1_i32_b64 s7, exec (8 -> wave-uniform U32)
        0xBE87_167E, // s_flbit_i32_b64 s7, exec (24 -> wave-uniform U32)
        0x8707_800C, // s_and_b32 s7, s12, 0 (0 -> wave-uniform U32 ballot)
        0x8007_0607, // s_add_u32 s7, s7, s6 (32 + 0 = 32)
    ]);
    w.extend(s_load_soffset(3, 24, 8, 7));
    w.extend(mimg(IMAGE_LOAD, 4, 2, 24, 0));
    w.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    w.extend(mubuf_word(BUFFER_STORE_DWORDX4, 4, 8, 40, 0, true));
    w.push(0xBF81_0000);

    let m = module(&w, false, false, 32).expect("scc cselect + mask reduction descriptor");
    dump_module("scc_cselect_uniform_descriptor", &m.words);
    let mut memory = heap_memory();
    let mut images = images();
    eval_spirv_wave_images(&m.words, &push(false, 0), 32, &mut memory, &mut images);
    let want_active = model_load(1, 0, 0);
    for lane in 0..32u64 {
        let want = if lane < 8 {
            want_active
        } else {
            [0xDEAD_0004, 0xDEAD_0005, 0xDEAD_0006, 0xDEAD_0007]
        };
        assert_eq!(lane_texel(&memory, lane), want, "lane {lane}");
    }

    // Passing the Ty::Bool saved mask `s[12:13]` directly into T# still refuses!
    let mut bad = w.clone();
    let at = bad.iter().position(|&x| x == 0xBEFE_040C).expect("restore");
    bad[at - 1] = 2 | (4 << 8) | ((12 >> 2) << 16); // rsrc = s[12:19] (s[12:13] is Ty::Bool)
    let err = module(&bad, false, false, 32).unwrap_err();
    assert_eq!(
        err,
        ShaderError::Unsupported {
            offset: error_offset(&err),
            what: "masked image load"
        }
    );
}

fn error_offset(error: &ShaderError) -> usize {
    match error {
        ShaderError::Unsupported { offset, .. } => *offset,
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_partial_wave_runs_the_waterfall_and_the_scc_exit() {
    // 20 launched lanes of a wave32: the retire step and both exits stay
    // exact. The wrexec result's unlaunched bits are provably zero (the
    // remaining-lanes mask starts from the entry EXEC and only narrows),
    // so the EXEC branch ballots only launched lanes to the same zero
    // test, and the ISA's `SCC = (EXEC != 0)` exit reads the same ballot
    // result (#379 round 2: wrexec is modelled in the unlaunched pass).
    check_load(false, 20, Exit::ExecNz);
    check_load(false, 20, Exit::Scc1);
}

#[test]
fn a_wave32_save_with_a_b32_move_of_exec_emits_cleanly() {
    // Wave32 `s_mov_b32 s2, exec_lo` is a pure bool mask copy (#390), and
    // `s_mov_b32 s2, exec_hi` writes a U32 upper dword that cannot feed `s_mov_b64 exec, s[2:3]`.
    let mut words = waterfall_words(false, Fetch::Load, Exit::ExecNz);
    let at = words
        .iter()
        .position(|&w| w == S_MOV_B64_S2_EXEC)
        .expect("save");
    words[at] = 0xBE82_037E; // s_mov_b32 s2, exec_lo
    let mod_b32 = module(&words, false, false, 32).expect("wave32 b32 exec_lo save emits");
    dump_module("waterfall_b32_exec_lo_save", &mod_b32.words);

    words[at] = 0xBE82_037F; // s_mov_b32 s2, exec_hi
    let error = module(&words, false, false, 32).unwrap_err();
    assert!(matches!(
        error,
        ShaderError::Unsupported {
            what: "s_mov_b64",
            ..
        }
    ));
}

#[test]
fn a_b32_retire_step_in_a_wave64_module_is_refused_by_name() {
    // `s_andn2_wrexec_b32` leaves `exec_hi` alone, which one boolean per
    // invocation cannot express in wave64 (the `s_and_saveexec_b32` rule).
    let mut words = waterfall_words(true, Fetch::Load, Exit::ExecNz);
    let at = words
        .iter()
        .position(|&w| w == S_ANDN2_WREXEC_B64_S4_S4)
        .expect("retire");
    words[at] = S_ANDN2_WREXEC_B32_S4_S4;
    let error = module(&words, true, false, 64).unwrap_err();
    assert!(matches!(
        error,
        ShaderError::Unsupported {
            what: "wave64 wrexec b32",
            ..
        }
    ));
}
