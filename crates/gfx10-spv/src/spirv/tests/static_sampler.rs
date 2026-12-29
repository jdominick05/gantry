//! #372 / #482: static samplers without materializing an S# in SGPRs
//! (`SgprBinding::StaticSampler` and `EmitOptions::with_static_sampler_sites`).
//!
//! `bin/texsample/static.rs` runs both Pass 1 (`SgprBinding::StaticSampler`)
//! and Pass 2 (`StaticSamplerSite` under full 106-SGPR reuse) on a device
//! through `VkHost`; change both.

use super::heap_image::{BUFFER_STORE_DWORDX4, IMAGE_LOAD, IMAGE_SAMPLE, image, mimg, put, s_lshl, t_record};
use super::image::interp as image_interp;
use super::root::{
    root_interp, root_refusal, s_load, s_load_soffset, s_mov_const, s_mov_sgpr, v_mov_const,
    v_mov_sgpr,
};
use super::*;
use crate::io::{Barycentric, Input, Io};
use crate::spirv::{
    EmitOptions, HeapBinding, HeapKind, MeshOptions, MeshShape, MeshTopology, StaticSamplerSite,
    VertexOptions, emit_compute_root_with, emit_compute_with_options, emit_fragment_root_with_options,
    emit_mesh_root_with_options, emit_vertex_root_with_options,
};
use std::collections::{HashMap, HashSet};

const IMAGE_SAMPLE_LZ: u32 = 0x27;
const BUFFER_LOAD_DWORD: u32 = 0x0C;
const DATA: u64 = 0x0000_0003_0000_3000;
const EXEC_LO: u32 = 126;

const fn s_add_u32(sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | (sdst << 16) | (ssrc1 << 8) | ssrc0
}

const fn s_load_imm(op: u32, sdata: u32, sbase: u32, offset: u32) -> [u32; 2] {
    [
        0xF400_0000 | (op << 18) | (sdata << 6) | (sbase >> 1),
        (125 << 25) | (offset & 0x001F_FFFF),
    ]
}

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
}

const fn v_mov_lit(vdst: u32, lit: u32) -> [u32; 2] {
    [0x7E00_02FF | (vdst << 17), lit]
}

const fn vintrp(op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32) -> u32 {
    0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
}

const fn exp_inst(
    target: u32,
    en: u32,
    v0: u32,
    v1: u32,
    v2: u32,
    v3: u32,
    compr: bool,
    done: bool,
    vm: bool,
) -> [u32; 2] {
    let w0 = 0xF800_0000
        | ((vm as u32) << 12)
        | ((done as u32) << 11)
        | ((compr as u32) << 10)
        | (target << 4)
        | en;
    let w1 = (v3 << 24) | (v2 << 16) | (v1 << 8) | v0;
    [w0, w1]
}

const RESOURCES: u64 = 0x0000_0001_0000_1000;
const SAMPLERS: u64 = 0x0000_0005_0000_5000;
const OUT: u64 = 0x0000_0004_0000_4000;
/// The two static-sampler table entries' slots (RFC 0005 binding 1).
const SLOT_0: u32 = 7;
const SLOT_1: u32 = 9;
/// The T# record's image slot.
const IMAGE_SLOT: u32 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SLoad {
    /// Both S# groups are static (no entry loads at all).
    Static,
    /// Both S# groups are loaded dynamically from the sampler table.
    Dynamic,
    /// The first group is static, the second loaded dynamically.
    Mixed,
}

/// The program: load the T# (image slot 3, 4x4) through a table pointer at
/// `s4`, sample it at the constant coordinate through the S# groups at
/// `s32` and `s36`, and store both results through the output descriptor
/// at `s40`.
///
/// ```text
/// s_mov_b32 s6, s4                 ; table pointer copy
/// s_mov_b32 s7, 0                  ; its high dword
/// s_load_dwordx8 s[24:31], s[6:7], 0        ; the T#
/// [s_mov_b32 s12, s5; s_mov_b32 s13, 0; s_load_dwordx4 s[32:35], s[12:13], 0]   ; dynamic group 0
/// [s_mov_b32 s14, s5; s_mov_b32 s15, 0; s_load_dwordx4 s[36:39], s[14:15], 16]  ; dynamic group 1
/// v_mov_b32 v2, s16                ; u
/// v_mov_b32 v3, s17                ; v
/// image_sample v[4:7], v[2:3], s[24:31], s[32:35]
/// image_sample v[8:11], v[2:3], s[24:31], s[36:39]
/// buffer_store_dwordx4 v[4:7], v1, s[40:43] offen
/// buffer_store_dwordx4 v[8:11], v1, s[40:43] offen:16
/// ```
fn words(load: SLoad) -> Vec<u32> {
    let mut w = vec![s_mov_sgpr(6, 4), s_mov_const(7, 128)];
    w.extend(s_load(3, 24, 6, 0));
    if load == SLoad::Dynamic {
        w.push(s_mov_sgpr(12, 5));
        w.push(s_mov_const(13, 128));
        w.extend(s_load(2, 32, 12, 0));
    }
    if load != SLoad::Static {
        // Dynamic and Mixed load the second group; Static loads neither.
        w.push(s_mov_sgpr(14, 5));
        w.push(s_mov_const(15, 128));
        w.extend(s_load(2, 36, 14, 16));
    }
    w.push(v_mov_sgpr(2, 16));
    w.push(v_mov_sgpr(3, 17));
    w.push(s_lshl(5, 18, 4));
    w.push(v_mov_sgpr(1, 5));
    w.extend(mimg(IMAGE_SAMPLE, 4, 2, 24, 32));
    w.extend(mimg(IMAGE_SAMPLE, 8, 2, 24, 36));
    w.extend(mubuf_word(BUFFER_STORE_DWORDX4, 4, 1, 40, 0, true));
    w.extend(mubuf_word(BUFFER_STORE_DWORDX4, 8, 1, 40, 16, true));
    w.push(0xBF81_0000);
    w
}

fn root_block(sampler_table: bool) -> RootBlock {
    RootBlock::layout(
        &[
            RootShape::Table(1),
            RootShape::Constants(3),
            RootShape::Descriptor,
        ],
        sampler_table,
    )
    .expect("layout")
}

fn static_group(base: u8, index: u32, count: u32) -> Vec<(u8, SgprBinding)> {
    (0..4)
        .map(|d| {
            (
                base + d as u8,
                SgprBinding::StaticSampler {
                    index,
                    count,
                    dword: d,
                },
            )
        })
        .collect()
}

fn bindings(load: SLoad) -> Vec<(u8, SgprBinding)> {
    let mut b = vec![(4, SgprBinding::TablePtr32 { field: 0, range: 0 })];
    if load != SLoad::Static {
        b.push((5, SgprBinding::SamplerTablePtr32));
    }
    b.extend((0..3).map(|d| (16 + d as u8, SgprBinding::Constant { field: 1, dword: d })));
    b.extend((0..4).map(|d| (40 + d as u8, SgprBinding::Descriptor { field: 2, dword: d })));
    match load {
        SLoad::Static => {
            b.extend(static_group(32, 0, 2));
            b.extend(static_group(36, 1, 2));
        }
        SLoad::Dynamic => {}
        SLoad::Mixed => b.extend(static_group(32, 0, 2)),
    }
    b
}

fn module(load: SLoad) -> Vec<u32> {
    let program = build(&words(load), false);
    let module = emit_compute_root(
        &program,
        &no_io(),
        &root_block(true),
        &bindings(load),
        [1, 1, 1],
        0,
    )
    .unwrap_or_else(|e| panic!("{load:?} translates: {e:?}"));
    dump_module(&format!("static_sampler_{load:?}"), &module.words);
    module.words
}

fn memory() -> HashMap<u64, u32> {
    let mut memory = HashMap::new();
    put(&mut memory, RESOURCES, &t_record(IMAGE_SLOT, 4, 4));
    put(&mut memory, SAMPLERS, &[SLOT_0, 0, 0, 0]);
    put(&mut memory, SAMPLERS + 16, &[SLOT_1, 0, 0, 0]);
    memory
}

fn run(load: SLoad, u: f32, v: f32) -> (Vec<(u32, u32, u32, u32)>, [u32; 8], Vec<u64>) {
    // Push block by dword offset: table range (0..2), constants (2..5:
    // u bits, v bits, output slot 0), padding (5..8), output descriptor
    // (8..12), sampler table address (12..14).
    let push = vec![
        RESOURCES as u32,
        (RESOURCES >> 32) as u32,
        u.to_bits(),
        v.to_bits(),
        0,
        0,
        0,
        0,
        OUT as u32,
        (OUT >> 32) as u32,
        64,
        0,
        SAMPLERS as u32,
        (SAMPLERS >> 32) as u32,
    ];
    let mut env = root_interp::Env {
        push,
        memory: memory(),
        sampled_2d: HashMap::from([(0, (1, 1, vec![[0; 4]])), (IMAGE_SLOT, image(IMAGE_SLOT))]),
        ..Default::default()
    };
    root_interp::run(&module(load), &mut env);
    let out = std::array::from_fn(|i| env.memory.get(&(OUT + 4 * i as u64)).copied().unwrap_or(0));
    (env.sampled_reads, out, env.loads)
}

#[test]
fn static_samplers_sample_through_the_table_without_sgpr_loads() {
    // Texel (2, 1) of the 4x4 image; both static entries and the dynamic
    // entry loads read the same table records, so all three programs read
    // the same image slot through sampler slots 7 and 9 and store the same
    // texel twice.
    let (x, y) = (2u32, 1u32);
    let u = (x as f32 + 0.5) / 4.0;
    let v = (y as f32 + 0.5) / 4.0;
    let want = image(IMAGE_SLOT).2[(y * 4 + x) as usize];
    let mut expected = [0u32; 8];
    expected[..4].copy_from_slice(&want);
    expected[4..].copy_from_slice(&want);

    for load in [SLoad::Static, SLoad::Dynamic, SLoad::Mixed] {
        let (reads, out, loads) = run(load, u, v);
        assert_eq!(
            reads,
            [(IMAGE_SLOT, SLOT_0, x, y), (IMAGE_SLOT, SLOT_1, x, y)],
            "{load:?} sampled through slots {SLOT_0} and {SLOT_1}"
        );
        assert_eq!(out, expected, "{load:?} stores the modelled texel twice");
        if load == SLoad::Static {
            // The static path loads word 0 of each table entry in the
            // shader: both entry addresses are dereferenced.
            assert!(loads.contains(&SAMPLERS), "entry 0 loaded: {loads:?}");
            assert!(
                loads.contains(&(SAMPLERS + 16)),
                "entry 1 loaded: {loads:?}"
            );
        }
    }
    // One sampler, sampled twice at different coordinates: the other
    // static entry (index 1 at s36) is not bound, so only entry 0 loads.
    let (reads, out, _) = run(SLoad::Static, 0.125, 0.875);
    let corner = image(IMAGE_SLOT).2[12];
    assert_eq!(
        reads,
        [(IMAGE_SLOT, SLOT_0, 0, 3), (IMAGE_SLOT, SLOT_1, 0, 3)]
    );
    assert_eq!(&out[..4], &corner);
}

#[test]
fn a_program_touching_every_sgpr_samples_through_two_static_samplers() {
    // Every SGPR s0..s105 is touched: the setup reads the table pointer
    // and constants, loads the T# into s24..s31 and the output offset into
    // v1, then writes zero to every other SGPR — including both static
    // S# groups (s32..s39), whose values the samples must ignore — before
    // sampling. There is no free SGPR pair for an entry load and no even
    // pair for a table pointer; the static bindings need neither.
    let mut w = vec![s_mov_sgpr(6, 4), s_mov_const(7, 128)];
    w.extend(s_load(3, 24, 6, 0));
    w.push(v_mov_sgpr(2, 16));
    w.push(v_mov_sgpr(3, 17));
    w.push(s_mov_const(5, 128));
    w.push(v_mov_sgpr(1, 5));
    for sgpr in 0..106u32 {
        let keep = (24..32).contains(&sgpr) || (40..44).contains(&sgpr);
        if !keep {
            w.push(s_mov_const(sgpr, 128));
        }
    }
    w.extend(mimg(IMAGE_SAMPLE, 4, 2, 24, 32));
    w.extend(mimg(IMAGE_SAMPLE, 8, 2, 24, 36));
    w.extend(mubuf_word(BUFFER_STORE_DWORDX4, 4, 1, 40, 0, true));
    w.extend(mubuf_word(BUFFER_STORE_DWORDX4, 8, 1, 40, 16, true));
    w.push(0xBF81_0000);

    let program = build(&w, false);
    let touched: std::collections::BTreeSet<u32> = program
        .blocks
        .iter()
        .flat_map(|block| &block.insts)
        .flat_map(|inst| inst.reads.iter().chain(&inst.writes))
        .filter_map(|(reg, _)| match reg {
            // The 106 hardware SGPRs; M0/EXEC/VCC reads are not operands.
            Reg::S(code) if u32::from(*code) < 106 => Some(u32::from(*code)),
            _ => None,
        })
        .collect();
    assert_eq!(
        touched,
        (0..106).collect::<std::collections::BTreeSet<_>>(),
        "the program touches every SGPR s0..s105"
    );

    let module = emit_compute_root(
        &program,
        &no_io(),
        &root_block(true),
        &bindings(SLoad::Static),
        [1, 1, 1],
        0,
    )
    .expect("no free SGPRs: the static path needs none");
    dump_module("static_sampler_full_touch", &module.words);

    // Run it on the interpreter with a coordinate in texel (3, 2): the
    // groups hold the touch loop's zeros, so a sampler slot read from the
    // SGPRs would be slot 0; the table entries give 7 and 9.
    let push = vec![
        RESOURCES as u32,
        (RESOURCES >> 32) as u32,
        0.875f32.to_bits(),
        0.625f32.to_bits(),
        0,
        0,
        0,
        0,
        OUT as u32,
        (OUT >> 32) as u32,
        64,
        0,
        SAMPLERS as u32,
        (SAMPLERS >> 32) as u32,
    ];
    let mut env = root_interp::Env {
        push,
        memory: memory(),
        sampled_2d: HashMap::from([(0, (1, 1, vec![[0; 4]])), (IMAGE_SLOT, image(IMAGE_SLOT))]),
        ..Default::default()
    };
    root_interp::run(&module.words, &mut env);
    assert_eq!(
        env.sampled_reads,
        [(IMAGE_SLOT, SLOT_0, 3, 2), (IMAGE_SLOT, SLOT_1, 3, 2)],
        "both samples read the static table entries, not the zeroed SGPRs"
    );
    let want = image(IMAGE_SLOT).2[2 * 4 + 3];
    let out: Vec<u32> = (0..8)
        .map(|i| env.memory.get(&(OUT + 4 * i as u64)).copied().unwrap_or(0))
        .collect();
    assert_eq!(&out[..4], &want);
    assert_eq!(&out[4..], &want);
}

#[test]
fn static_sampler_refusals_are_named() {
    let program = build(&words(SLoad::Static), false);
    let root = root_block(true);

    // An index at or past the declared table size (including an empty
    // table) is out of range.
    let mut b = bindings(SLoad::Static);
    for entry in b.iter_mut() {
        if let SgprBinding::StaticSampler { index, .. } = &mut entry.1 {
            *index = 2;
        }
    }
    assert_eq!(
        root_refusal(&program, &no_io(), &root, &b),
        "static sampler index"
    );
    let mut b = bindings(SLoad::Static);
    for entry in b.iter_mut() {
        if let SgprBinding::StaticSampler { count, .. } = &mut entry.1 {
            *count = 0;
        }
    }
    assert_eq!(
        root_refusal(&program, &no_io(), &root, &b),
        "static sampler index"
    );

    // A dword field past the 4-dword S#.
    let mut b = bindings(SLoad::Static);
    b[0].1 = SgprBinding::StaticSampler {
        index: 0,
        count: 2,
        dword: 4,
    };
    assert_eq!(
        root_refusal(&program, &no_io(), &root, &b),
        "static sampler dword"
    );

    // An incomplete group: dword 3 of the first group is not bound.
    let mut b = bindings(SLoad::Static);
    b.retain(|&(sgpr, _)| sgpr != 35);
    assert_eq!(
        root_refusal(&program, &no_io(), &root, &b),
        "static sampler width"
    );

    // A group whose dwords name two different entries.
    let mut b = bindings(SLoad::Static);
    for entry in b.iter_mut() {
        if entry.0 == 34
            && let SgprBinding::StaticSampler { index, .. } = &mut entry.1
        {
            *index = 1;
        }
    }
    assert_eq!(
        root_refusal(&program, &no_io(), &root, &b),
        "static sampler width"
    );

    // No sampler table in the block.
    assert_eq!(
        root_refusal(
            &program,
            &no_io(),
            &root_block(false),
            &bindings(SLoad::Static)
        ),
        "sampler table"
    );

    // A group bound one SGPR past the operand's aligned base overlaps the
    // first sample's operand (s32..s36) partly: s33..s36 are static, s32
    // is not.
    let mut b = bindings(SLoad::Static);
    b.retain(|&(sgpr, _)| !(32..40).contains(&sgpr));
    b.extend(static_group(33, 0, 2));
    assert_eq!(
        root_refusal(&program, &no_io(), &root, &b),
        "static sampler partially bound"
    );

    // A group SGPR read by a copy between the loads and the samples.
    let mut w = words(SLoad::Static);
    w.insert(w.len() - 9, s_mov_sgpr(50, 32));
    let copied = build(&w, false);
    assert_eq!(
        root_refusal(&copied, &no_io(), &root, &bindings(SLoad::Static)),
        "static sampler read"
    );

    // A group SGPR read as a T# operand.
    let mut w = words(SLoad::Static);
    let at = w.len() - 9;
    w[at..at + 2].copy_from_slice(&mimg(IMAGE_SAMPLE, 4, 2, 32, 36));
    let as_rsrc = build(&w, false);
    assert_eq!(
        root_refusal(&as_rsrc, &no_io(), &root, &bindings(SLoad::Static)),
        "static sampler read"
    );

    // The T# operand is the sampler's own group: the sampler exemption is
    // per operand, so reading the group as a T# (rsrc s32, samp s32) is a
    // static sampler read, not a sample through the zero placeholder.
    let mut w = words(SLoad::Static);
    let at = w.len() - 9;
    w[at..at + 2].copy_from_slice(&mimg(IMAGE_SAMPLE, 4, 2, 32, 32));
    let rsrc_is_sampler = build(&w, false);
    assert_eq!(
        root_refusal(&rsrc_is_sampler, &no_io(), &root, &bindings(SLoad::Static)),
        "static sampler read"
    );

    // A T# starting below the group whose 8 dwords reach into it (rsrc
    // s28 covers s32..s36, the first group) is the same refusal, even
    // though the sampler operand itself is exact. (MIMG rsrc codes are
    // multiples of 4, so s28 is the encodable base below s29.)
    let mut w = words(SLoad::Static);
    let at = w.len() - 9;
    w[at..at + 2].copy_from_slice(&mimg(IMAGE_SAMPLE, 4, 2, 28, 32));
    let rsrc_overlaps = build(&w, false);
    assert_eq!(
        root_refusal(&rsrc_overlaps, &no_io(), &root, &bindings(SLoad::Static)),
        "static sampler read"
    );
}

fn find_inst_sites(program: &Program, name: &str) -> Vec<(usize, usize)> {
    let mut sites = Vec::new();
    for (bi, block) in program.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            if inst.name() == name {
                sites.push((bi, ii));
            }
        }
    }
    sites
}

fn assert_all_decorations_defined(words: &[u32]) {
    let mut defined_ids = HashSet::new();
    let mut decorated_ids = Vec::new();
    let mut idx = 5usize;
    while idx < words.len() {
        let word = words[idx];
        let count = (word >> 16) as usize;
        let op = word & 0xFFFF;
        let args = &words[idx + 1..idx + count];
        match op {
            71 => {
                // OpDecorate <id> <dec> ...
                if let Some(&target) = args.first() {
                    decorated_ids.push(target);
                }
            }
            // Instructions without a result ID.
            2..=10 | 14..=17 | 56 | 62 | 72..=76 | 247 | 249 | 250 | 252 | 253 => {}
            // Instructions whose result ID is operand 0 (`OpExtInstImport`, `OpType*`, `OpLabel`).
            11 | 19..=33 | 248 => {
                if let Some(&id) = args.first() {
                    defined_ids.insert(id);
                }
            }
            // Typed value-producing instructions (`<result_type> <result_id> ...`).
            _ => {
                if args.len() >= 2 {
                    defined_ids.insert(args[1]);
                }
            }
        }
        idx += count;
    }
    for target in decorated_ids {
        assert!(
            defined_ids.contains(&target),
            "OpDecorate target %{target} is not defined in module"
        );
    }
}

#[test]
fn static_sampler_site_basic_compute() {
    let mut w = vec![s_mov_sgpr(6, 4), s_mov_const(7, 128)];
    w.extend(s_load(3, 24, 6, 0));
    w.push(v_mov_sgpr(2, 16));
    w.push(v_mov_sgpr(3, 17));
    w.push(s_lshl(5, 18, 4));
    w.push(v_mov_sgpr(1, 5));
    w.extend(mimg(IMAGE_SAMPLE_LZ, 4, 2, 24, 32));
    w.extend(mubuf_word(BUFFER_STORE_DWORDX4, 4, 1, 40, 0, true));
    w.push(0xBF81_0000);

    let program = build(&w, false);
    let sites = find_inst_sites(&program, "image_sample_lz");
    assert_eq!(sites.len(), 1);
    let (block, inst) = sites[0];

    let b = vec![
        (4, SgprBinding::TablePtr32 { field: 0, range: 0 }),
        (16, SgprBinding::Constant { field: 1, dword: 0 }),
        (17, SgprBinding::Constant { field: 1, dword: 1 }),
        (18, SgprBinding::Constant { field: 1, dword: 2 }),
        (40, SgprBinding::Descriptor { field: 2, dword: 0 }),
        (41, SgprBinding::Descriptor { field: 2, dword: 1 }),
        (42, SgprBinding::Descriptor { field: 2, dword: 2 }),
        (43, SgprBinding::Descriptor { field: 2, dword: 3 }),
    ];
    let options = EmitOptions::default().with_static_sampler_sites([StaticSamplerSite {
        block,
        inst,
        index: 0,
        count: 2,
    }]);
    let module = emit_compute_root_with(&program, &no_io(), &root_block(true), &b, [1, 1, 1], 0, options)
        .expect("StaticSamplerSite translates with zero sampler SGPR bindings");
    dump_module("static_sampler_site_basic_compute", &module.words);

    let (x, y) = (2u32, 1u32);
    let u = (x as f32 + 0.5) / 4.0;
    let v = (y as f32 + 0.5) / 4.0;
    let push = vec![
        RESOURCES as u32,
        (RESOURCES >> 32) as u32,
        u.to_bits(),
        v.to_bits(),
        0,
        0,
        0,
        0,
        OUT as u32,
        (OUT >> 32) as u32,
        64,
        0,
        SAMPLERS as u32,
        (SAMPLERS >> 32) as u32,
    ];
    let mut env = root_interp::Env {
        push,
        memory: memory(),
        sampled_2d: HashMap::from([(0, (1, 1, vec![[0; 4]])), (IMAGE_SLOT, image(IMAGE_SLOT))]),
        ..Default::default()
    };
    root_interp::run(&module.words, &mut env);
    assert_eq!(env.sampled_reads, [(IMAGE_SLOT, SLOT_0, x, y)]);
    assert!(env.loads.contains(&SAMPLERS));
    assert!(env.loads.contains(&(SAMPLERS + 4)));
    let want = image(IMAGE_SLOT).2[(y * 4 + x) as usize];
    let out: [u32; 4] =
        std::array::from_fn(|i| env.memory.get(&(OUT + 4 * i as u64)).copied().unwrap_or(0));
    assert_eq!(out, want);
}

#[test]
fn static_sampler_site_reused_sgprs_alu_smem_buffer_tsharp() {
    // Sampler operand `s[4..8]` is reused across:
    // 1. Root Descriptor V# in `s[4..8]`: `s_add_u32` (ALU), `s_load_dword` (SMEM),
    //    `buffer_load_dword` (buffer V#),
    // 2. Loaded T# `s[4..12]` (`s_load_dwordx8`) used as BOTH `image_load` and as
    //    `rsrc` of the SAME `image_sample_lz` whose `sampler` operand is `s[4..8]`!
    let mut w = vec![
        s_add_u32(20, 4, 5), // ALU reading s4, s5
    ];
    w.extend(s_load(0, 21, 4, 0)); // SMEM reading s[4:5]
    w.push(v_mov_const(0, 128)); // v0 = 0
    w.extend(mubuf_word(BUFFER_LOAD_DWORD, 10, 0, 4, 0, false)); // buffer_load_dword v10, s[4:7]
    w.push(s_mov_sgpr(2, 16));
    w.push(s_mov_const(3, 128));
    w.extend(s_load(3, 4, 2, 0)); // T# -> s[4:11]
    w.push(v_mov_const(1, 129)); // v1 = 1
    w.push(v_mov_const(2, 130)); // v2 = 2
    w.extend(mimg(IMAGE_LOAD, 12, 1, 4, 0)); // image_load v[12:15], v[1:2], s[4:11]
    w.push(v_mov_sgpr(2, 17)); // u
    w.push(v_mov_sgpr(3, 18)); // v
    w.extend(mimg(IMAGE_SAMPLE_LZ, 4, 2, 4, 4)); // rsrc=s[4:11], sampler=s[4:7] (same SGPRs!)
    w.push(v_mov_sgpr(11, 20)); // ALU result -> v11
    w.extend(mubuf_word(BUFFER_STORE_DWORDX4, 4, 0, 40, 0, true)); // sample -> OUT+0
    w.extend(mubuf_word(BUFFER_STORE_DWORDX4, 12, 0, 40, 16, true)); // image_load -> OUT+16
    w.extend(mubuf_word(BUFFER_STORE_DWORDX4, 10, 0, 40, 32, true)); // v10, v11 -> OUT+32
    w.push(v_mov_sgpr(12, 21)); // SMEM result -> v12
    w.extend(mubuf_word(BUFFER_STORE_DWORDX4, 12, 0, 40, 48, true)); // v12 (SMEM) -> OUT+48
    w.push(0xBF81_0000);

    let program = build(&w, false);
    let sites = find_inst_sites(&program, "image_sample_lz");
    assert_eq!(sites.len(), 1);
    let (block, inst) = sites[0];

    let root = RootBlock::layout(
        &[
            RootShape::Descriptor,
            RootShape::Table(1),
            RootShape::Constants(3),
            RootShape::Descriptor,
        ],
        true,
    )
    .expect("layout");
    let b = vec![
        (4, SgprBinding::Descriptor { field: 0, dword: 0 }),
        (5, SgprBinding::Descriptor { field: 0, dword: 1 }),
        (6, SgprBinding::Descriptor { field: 0, dword: 2 }),
        (7, SgprBinding::Descriptor { field: 0, dword: 3 }),
        (16, SgprBinding::TablePtr32 { field: 1, range: 0 }),
        (17, SgprBinding::Constant { field: 2, dword: 0 }),
        (18, SgprBinding::Constant { field: 2, dword: 1 }),
        (40, SgprBinding::Descriptor { field: 3, dword: 0 }),
        (41, SgprBinding::Descriptor { field: 3, dword: 1 }),
        (42, SgprBinding::Descriptor { field: 3, dword: 2 }),
        (43, SgprBinding::Descriptor { field: 3, dword: 3 }),
    ];
    let options = EmitOptions::default().with_static_sampler_sites([StaticSamplerSite {
        block,
        inst,
        index: 1,
        count: 2,
    }]);
    let module = emit_compute_root_with(&program, &no_io(), &root, &b, [1, 1, 1], 0, options)
        .expect("reused s[4:7] across ALU/SMEM/buffer/T#/static sampler translates");
    dump_module("static_sampler_site_reused_sgprs", &module.words);

    let (x, y) = (1u32, 2u32);
    let u = (x as f32 + 0.5) / 4.0;
    let v = (y as f32 + 0.5) / 4.0;
    // Root layout: Descriptor(0..4), Table(4..6), Constants(6..9), pad(9..12),
    // Descriptor(12..16), SamplerTable(16..18).
    let push = vec![
        DATA as u32,
        (DATA >> 32) as u32,
        16,
        0,
        RESOURCES as u32,
        (RESOURCES >> 32) as u32,
        u.to_bits(),
        v.to_bits(),
        0,
        0,
        0,
        0,
        OUT as u32,
        (OUT >> 32) as u32,
        128,
        0,
        SAMPLERS as u32,
        (SAMPLERS >> 32) as u32,
    ];
    let mut mem = memory();
    mem.insert(DATA, 0xCAFE_BABE);
    let mut env = root_interp::Env {
        push,
        memory: mem,
        sampled_2d: HashMap::from([(0, (1, 1, vec![[0; 4]])), (IMAGE_SLOT, image(IMAGE_SLOT))]),
        ..Default::default()
    };
    root_interp::run(&module.words, &mut env);

    assert_eq!(env.sampled_reads, [(IMAGE_SLOT, SLOT_1, x, y)]);
    let read4 = |base: u64| -> [u32; 4] {
        std::array::from_fn(|i| env.memory.get(&(base + 4 * i as u64)).copied().unwrap_or(0))
    };
    assert_eq!(read4(OUT), image(IMAGE_SLOT).2[(y * 4 + x) as usize]);
    assert_eq!(read4(OUT + 16), image(IMAGE_SLOT).2[(2 * 4 + 1) as usize]);
    assert_eq!(env.memory[&(OUT + 32)], 0xCAFE_BABE); // buffer_load_dword v10
    assert_eq!(
        env.memory[&(OUT + 36)],
        (DATA as u32).wrapping_add((DATA >> 32) as u32)
    ); // s_add_u32
    assert_eq!(env.memory[&(OUT + 48)], 0xCAFE_BABE); // s_load_dword
}

#[test]
fn static_sampler_site_two_samplers_same_sgprs_plus_dynamic() {
    // Three `image_sample_lz` sites ALL naming `s[8..12]`:
    // - Site 0: StaticSamplerSite index 0 (SLOT_0)
    // - Site 1: StaticSamplerSite index 1 (SLOT_1)
    // - Site 2: Dynamic S# loaded into `s[8..12]` from SamplerTable + 32 (SLOT_2)
    const SLOT_2: u32 = 13;
    let mut w = vec![s_mov_sgpr(6, 4), s_mov_const(7, 128)];
    w.extend(s_load(3, 24, 6, 0)); // T# -> s[24:31]
    w.push(v_mov_sgpr(2, 16));
    w.push(v_mov_sgpr(3, 17));
    w.extend(mimg(IMAGE_SAMPLE_LZ, 4, 2, 24, 8)); // site 0: static 0
    w.extend(mimg(IMAGE_SAMPLE_LZ, 8, 2, 24, 8)); // site 1: static 1
    w.push(s_mov_sgpr(12, 5));
    w.push(s_mov_const(13, 128));
    w.extend(s_load(2, 8, 12, 32)); // dynamic S# -> s[8:11]
    w.extend(mimg(IMAGE_SAMPLE_LZ, 12, 2, 24, 8)); // site 2: dynamic
    w.push(v_mov_const(1, 128));
    w.extend(mubuf_word(BUFFER_STORE_DWORDX4, 4, 1, 40, 0, true));
    w.extend(mubuf_word(BUFFER_STORE_DWORDX4, 8, 1, 40, 16, true));
    w.extend(mubuf_word(BUFFER_STORE_DWORDX4, 12, 1, 40, 32, true));
    w.push(0xBF81_0000);

    let program = build(&w, false);
    let sites = find_inst_sites(&program, "image_sample_lz");
    assert_eq!(sites.len(), 3);
    let b = vec![
        (4, SgprBinding::TablePtr32 { field: 0, range: 0 }),
        (5, SgprBinding::SamplerTablePtr32),
        (16, SgprBinding::Constant { field: 1, dword: 0 }),
        (17, SgprBinding::Constant { field: 1, dword: 1 }),
        (18, SgprBinding::Constant { field: 1, dword: 2 }),
        (40, SgprBinding::Descriptor { field: 2, dword: 0 }),
        (41, SgprBinding::Descriptor { field: 2, dword: 1 }),
        (42, SgprBinding::Descriptor { field: 2, dword: 2 }),
        (43, SgprBinding::Descriptor { field: 2, dword: 3 }),
    ];
    let options = EmitOptions::default().with_static_sampler_sites([
        StaticSamplerSite {
            block: sites[0].0,
            inst: sites[0].1,
            index: 0,
            count: 2,
        },
        StaticSamplerSite {
            block: sites[1].0,
            inst: sites[1].1,
            index: 1,
            count: 2,
        },
    ]);
    let module = emit_compute_root_with(&program, &no_io(), &root_block(true), &b, [1, 1, 1], 0, options)
        .expect("mixed static + dynamic on same s[8..12] translates");
    dump_module("static_sampler_site_same_sgprs_mixed", &module.words);

    let (x, y) = (3u32, 0u32);
    let mut mem = memory();
    put(&mut mem, SAMPLERS + 32, &[SLOT_2, 0, 0, 0]);
    let push = vec![
        RESOURCES as u32,
        (RESOURCES >> 32) as u32,
        ((x as f32 + 0.5) / 4.0).to_bits(),
        ((y as f32 + 0.5) / 4.0).to_bits(),
        0,
        0,
        0,
        0,
        OUT as u32,
        (OUT >> 32) as u32,
        128,
        0,
        SAMPLERS as u32,
        (SAMPLERS >> 32) as u32,
    ];
    let mut env = root_interp::Env {
        push,
        memory: mem,
        sampled_2d: HashMap::from([(0, (1, 1, vec![[0; 4]])), (IMAGE_SLOT, image(IMAGE_SLOT))]),
        ..Default::default()
    };
    root_interp::run(&module.words, &mut env);
    assert_eq!(
        env.sampled_reads,
        [
            (IMAGE_SLOT, SLOT_0, x, y),
            (IMAGE_SLOT, SLOT_1, x, y),
            (IMAGE_SLOT, SLOT_2, x, y),
        ]
    );
}

#[test]
fn static_sampler_site_all_106_sgprs_occupied_and_demo_mirror() {
    // Mirror of `bin/texsample/static.rs::site_reuse_words()` (Pass 2):
    // touches all 106 SGPRs (`s0..s105`), reuses `s[32:35]` across dynamic
    // SamplerHeap sample, ALU (`s_add_u32`), SMEM (`s_load_dwordx8`), zeroing,
    // and 4 `StaticSamplerSite` samples (`RGBA8` + `R32Uint` #429).
    let mut w = vec![s_mov_const(9, 128), s_mov_const(11, 128), s_lshl(7, 16, 5)];
    w.extend(s_load_soffset(3, 24, 8, 7)); // RGBA8 T# -> s[24:31]
    w.extend(s_load_imm(2, 32, 10, 0)); // dynamic S# -> s[32:35]
    w.push(v_mov_sgpr(2, 17));
    w.push(v_mov_sgpr(3, 18));
    w.push(s_lshl(5, 19, 4));
    w.push(v_mov_sgpr(1, 5));
    w.extend(mimg(IMAGE_SAMPLE_LZ, 4, 2, 24, 32));
    w.push(s_add_u32(4, 32, 33));
    w.push(s_mov_sgpr(32, 8));
    w.push(s_mov_const(33, 128));
    w.extend(s_load_imm(3, 48, 32, 32));
    for sgpr in 0..106u32 {
        let keep =
            (24..32).contains(&sgpr) || (40..44).contains(&sgpr) || (48..56).contains(&sgpr);
        if !keep {
            w.push(s_mov_const(sgpr, 128));
        }
    }
    w.extend(mimg(IMAGE_SAMPLE_LZ, 8, 2, 24, 32));
    w.extend(mimg(IMAGE_SAMPLE_LZ, 12, 2, 24, 32));
    w.extend(mimg(IMAGE_SAMPLE_LZ, 16, 2, 48, 32));
    w.extend(mimg(IMAGE_SAMPLE_LZ, 20, 2, 48, 32));
    w.extend(mubuf_word(BUFFER_STORE_DWORDX4, 4, 1, 40, 0, true));
    w.extend(mubuf_word(BUFFER_STORE_DWORDX4, 8, 1, 40, 16, true));
    w.extend(mubuf_word(BUFFER_STORE_DWORDX4, 12, 1, 40, 32, true));
    w.extend(mubuf_word(BUFFER_STORE_DWORDX4, 16, 1, 40, 48, true));
    w.extend(mubuf_word(BUFFER_STORE_DWORDX4, 20, 1, 40, 64, true));
    w.push(0xBF81_0000);

    let program = build(&w, false);
    let touched: std::collections::BTreeSet<u32> = program
        .blocks
        .iter()
        .flat_map(|block| &block.insts)
        .flat_map(|inst| inst.reads.iter().chain(&inst.writes))
        .filter_map(|(reg, _)| match reg {
            Reg::S(code) if u32::from(*code) < 106 => Some(u32::from(*code)),
            _ => None,
        })
        .collect();
    assert_eq!(touched, (0..106).collect());

    let sites = find_inst_sites(&program, "image_sample_lz");
    assert_eq!(sites.len(), 5);
    let root = RootBlock::layout(
        &[
            RootShape::Heap(HeapKind::Resource),
            RootShape::Heap(HeapKind::Sampler),
            RootShape::Constants(4),
            RootShape::Descriptor,
        ],
        true,
    )
    .expect("layout");
    let mut b = vec![
        (8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 })),
        (10, SgprBinding::Heap(HeapBinding::Ptr32 { field: 1 })),
    ];
    b.extend((0..4).map(|d| (16 + d as u8, SgprBinding::Constant { field: 2, dword: d })));
    b.extend((0..4).map(|d| (40 + d as u8, SgprBinding::Descriptor { field: 3, dword: d })));
    let options = EmitOptions::default().with_static_sampler_sites([
        StaticSamplerSite {
            block: sites[1].0,
            inst: sites[1].1,
            index: 0,
            count: 2,
        },
        StaticSamplerSite {
            block: sites[2].0,
            inst: sites[2].1,
            index: 1,
            count: 2,
        },
        StaticSamplerSite {
            block: sites[3].0,
            inst: sites[3].1,
            index: 0,
            count: 2,
        },
        StaticSamplerSite {
            block: sites[4].0,
            inst: sites[4].1,
            index: 1,
            count: 2,
        },
    ]);
    let module = emit_compute_root_with(&program, &no_io(), &root, &b, [1, 1, 1], 0, options)
        .expect("all 106 SGPRs occupied + reuse translates");
    dump_module("static_sampler_site_demo_mirror", &module.words);

    const DYN_SLOT: u32 = 11;
    const U32_IMAGE_SLOT: u32 = 12;
    let mut mem = HashMap::new();
    put(&mut mem, RESOURCES, &t_record(IMAGE_SLOT, 4, 4));
    let mut r32u_t = t_record(U32_IMAGE_SLOT, 4, 4);
    r32u_t[1] |= 0x14 << 20; // FORMAT = R32Uint
    put(&mut mem, RESOURCES + 32, &r32u_t);
    put(&mut mem, SAMPLERS, &[SLOT_0, 0, 0, 0]);
    put(&mut mem, SAMPLERS + 16, &[SLOT_1, SAMPLER_FLOAT_ONLY, 0, 0]);
    const DYN_HEAP: u64 = 0x0000_0002_0000_2000;
    put(&mut mem, DYN_HEAP, &[DYN_SLOT, 0, 0, 0]);

    let (x, y) = (2u32, 3u32);
    // ResourceHeap(0..4), SamplerHeap(4..8), Constants(8..12), Descriptor(12..16),
    // SamplerTable(16..18).
    let push = vec![
        RESOURCES as u32,
        (RESOURCES >> 32) as u32,
        64,
        0,
        DYN_HEAP as u32,
        (DYN_HEAP >> 32) as u32,
        16,
        0,
        0,
        ((x as f32 + 0.5) / 4.0).to_bits(),
        ((y as f32 + 0.5) / 4.0).to_bits(),
        0,
        OUT as u32,
        (OUT >> 32) as u32,
        128,
        0,
        SAMPLERS as u32,
        (SAMPLERS >> 32) as u32,
    ];
    let mut env = root_interp::Env {
        push,
        memory: mem,
        sampled_2d: HashMap::from([
            (0, (1, 1, vec![[0; 4]])),
            (IMAGE_SLOT, image(IMAGE_SLOT)),
            (U32_IMAGE_SLOT, image(U32_IMAGE_SLOT)),
        ]),
        ..Default::default()
    };
    root_interp::run(&module.words, &mut env);
    // Sample 4 (U32_IMAGE_SLOT + SLOT_1 with SAMPLER_FLOAT_ONLY) is blocked by #429 guard!
    assert_eq!(
        env.sampled_reads,
        [
            (IMAGE_SLOT, DYN_SLOT, x, y),
            (IMAGE_SLOT, SLOT_0, x, y),
            (IMAGE_SLOT, SLOT_1, x, y),
            (U32_IMAGE_SLOT, SLOT_0, x, y),
        ]
    );
    let read4 = |base: u64| -> [u32; 4] {
        std::array::from_fn(|i| env.memory.get(&(base + 4 * i as u64)).copied().unwrap_or(0))
    };
    let want_rgba = image(IMAGE_SLOT).2[(y * 4 + x) as usize];
    let want_u32 = image(U32_IMAGE_SLOT).2[(y * 4 + x) as usize];
    assert_eq!(read4(OUT), want_rgba);
    assert_eq!(read4(OUT + 16), want_rgba);
    assert_eq!(read4(OUT + 32), want_rgba);
    assert_eq!(read4(OUT + 48), want_u32);
    assert_eq!(read4(OUT + 64), [0, 0, 0, 0]);
}

#[test]
fn static_sampler_site_unbound_input_and_dead_phi_no_dangling_nonuniform() {
    // Sampler SGPRs `s[4..8]` are BOTH unbound `program.inputs` (else arm) AND
    // fed by a branch-partial dead phi (`s_cbranch_scc0` writing `s[4..8]` only
    // on the fallthrough arm). Must translate with zero `"phi argument is
    // undefined"`, zero `"sampler descriptor is not defined"`, and zero
    // dangling `OpDecorate NonUniform`.
    let mut w = vec![
        s_mov_sgpr(2, 16),
        s_mov_const(3, 128),
    ];
    w.extend(s_load(3, 24, 2, 0)); // T# -> s[24:31]
    w.push(0xBF06_8011); // s_cmp_eq_u32 s17, 0
    w.push(0xBF84_0004); // s_cbranch_scc0 +4 (skip 4 dwords to merge)
    w.push(s_mov_const(4, 129));
    w.push(s_mov_const(5, 130));
    w.push(s_mov_const(6, 131));
    w.push(s_mov_const(7, 132));
    // merge block:
    w.push(v_mov_const(2, 240)); // 0.5
    w.push(v_mov_const(3, 240)); // 0.5
    w.extend(mimg(IMAGE_SAMPLE_LZ, 8, 2, 24, 4));
    w.push(v_mov_const(1, 128));
    w.extend(mubuf_word(BUFFER_STORE_DWORDX4, 8, 1, 40, 0, true));
    w.push(0xBF81_0000);

    let program = build(&w, false);
    assert!(
        (4..8u8).all(|s| program.inputs.iter().any(|&(r, _)| r == Reg::S(s))),
        "s[4..8] are unbound program.inputs"
    );
    let sites = find_inst_sites(&program, "image_sample_lz");
    assert_eq!(sites.len(), 1);
    let (block, inst) = sites[0];
    assert!(
        !program.blocks[block].phis.is_empty(),
        "merge block holds dead phis for s[4..8]"
    );

    let b = vec![
        (16, SgprBinding::TablePtr32 { field: 0, range: 0 }),
        (17, SgprBinding::Constant { field: 1, dword: 0 }),
        (40, SgprBinding::Descriptor { field: 2, dword: 0 }),
        (41, SgprBinding::Descriptor { field: 2, dword: 1 }),
        (42, SgprBinding::Descriptor { field: 2, dword: 2 }),
        (43, SgprBinding::Descriptor { field: 2, dword: 3 }),
    ];
    let options = EmitOptions::default().with_static_sampler_sites([StaticSamplerSite {
        block,
        inst,
        index: 0,
        count: 1,
    }]);
    let module = emit_compute_root_with(&program, &no_io(), &root_block(true), &b, [1, 1, 1], 0, options)
        .expect("unbound input + dead phi sampler translates cleanly");
    dump_module("static_sampler_site_unbound_dead_phi", &module.words);
    assert_all_decorations_defined(&module.words);

    let push = vec![
        RESOURCES as u32,
        (RESOURCES >> 32) as u32,
        0,
        0,
        0,
        0,
        0,
        0,
        OUT as u32,
        (OUT >> 32) as u32,
        64,
        0,
        SAMPLERS as u32,
        (SAMPLERS >> 32) as u32,
    ];
    let mut env = root_interp::Env {
        push,
        memory: memory(),
        sampled_2d: HashMap::from([(0, (1, 1, vec![[0; 4]])), (IMAGE_SLOT, image(IMAGE_SLOT))]),
        ..Default::default()
    };
    root_interp::run(&module.words, &mut env);
    assert_eq!(env.sampled_reads, [(IMAGE_SLOT, SLOT_0, 2, 2)]);
}

#[test]
fn static_sampler_site_fragment_helper_lane_and_wqm() {
    const OLD_BITS: u32 = 0xDEAD_7777;
    let quad_uv = [
        (0.125f32, 0.125f32),
        (0.375, 0.125),
        (0.125, 0.375),
        (0.375, 0.375),
    ];
    let mip0: Vec<[u32; 4]> = (0..16u32)
        .map(|i| [100 + i * 10, 101 + i * 10, 102 + i * 10, 103 + i * 10])
        .collect();
    let mip1: Vec<[u32; 4]> = vec![[500, 501, 502, 503]; 4];
    let mip2: Vec<[u32; 4]> = vec![[600, 601, 602, 603]; 1];

    // 1. WQM bracket + implicit-LOD `image_sample` with `StaticSamplerSite`
    //    on reused `s[8..12]` (`s_add_u32` reads `s8, s9`), then `fi=1`
    //    quad-local DPP reading helper lane 1's sampled result (`helper_lane`
    //    must accept!), then `buffer_store_dwordx4` under entry `HelperOff`
    //    EXEC plus `exp mrt0`.
    let mut w = vec![
        sop1(0x04, 12, EXEC_LO), // s_mov_b64 s[12:13], exec (HelperOff)
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec
        vintrp(0, 4, 0, 0, 0),
        vintrp(1, 4, 0, 0, 1),
        vintrp(0, 5, 0, 1, 0),
        vintrp(1, 5, 0, 1, 1),
        vintrp(0, 11, 0, 2, 0), // lane * 16 byte offset in attr0.z
        vintrp(1, 11, 0, 2, 1),
        s_add_u32(14, 8, 9), // reuse s[8..12] in ALU
    ];
    w.extend(mimg(IMAGE_SAMPLE, 6, 4, 0, 8)); // image_sample v[6:9], v[4:5], s[0:7], s[8:11]
    w.push(sop1(0x04, EXEC_LO, 12)); // s_mov_b64 exec, s[12:13]
    w.push(0x7E14_02FA); // v_mov_b32_dpp v10, v6 quad_perm:[1,1,1,1] fi:1
    w.push((1 << 18) | (0xF << 24) | (0xF << 28) | (0x55 << 8) | 6);
    w.push(0x7E0C_030A); // v_mov_b32 v6, v10
    w.push(0x7E16_0F0B); // v_cvt_u32_f32 v11, v11
    w.extend(mubuf_word(BUFFER_STORE_DWORDX4, 6, 11, 16, 0, true));
    w.extend(exp_inst(0, 0xF, 6, 7, 8, 9, false, true, true));
    w.push(0xBF81_0000);

    let program = build(&w, false);
    let sites = find_inst_sites(&program, "image_sample");
    assert_eq!(sites.len(), 1);
    let io = Io {
        inputs: vec![
            (
                program.inputs.iter().find(|&&(r, _)| r == Reg::V(0)).unwrap().1,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 0,
                },
            ),
            (
                program.inputs.iter().find(|&&(r, _)| r == Reg::V(1)).unwrap().1,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 1,
                },
            ),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Constants(12), RootShape::Descriptor], true)
        .expect("frag root");
    let mut b: Vec<(u8, SgprBinding)> = (0..12u8)
        .map(|s| (s, SgprBinding::Constant { field: 0, dword: u32::from(s) }))
        .collect();
    b.extend((0..4u8).map(|d| (16 + d, SgprBinding::Descriptor { field: 1, dword: u32::from(d) })));

    let lane_inputs: Vec<Vec<(u32, u32, [u32; 4])>> = quad_uv
        .iter()
        .enumerate()
        .map(|(lane, &(u, v))| {
            vec![(
                30,
                0,
                [u.to_bits(), v.to_bits(), ((lane * 16) as f32).to_bits(), 0],
            )]
        })
        .collect();
    let mut base_mem = std::collections::BTreeMap::new();
    base_mem.insert(SAMPLERS, SLOT_0);
    base_mem.insert(SAMPLERS + 16, SLOT_1);
    for l in 0..4u64 {
        for c in 0..4u64 {
            base_mem.insert(OUT + l * 16 + c * 4, OLD_BITS);
        }
    }
    let push = vec![
        IMAGE_SLOT,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        OUT as u32,
        (OUT >> 32) as u32,
        64,
        0,
        SAMPLERS as u32,
        (SAMPLERS >> 32) as u32,
    ];

    for (index, want_sampler) in [(0u32, SLOT_0), (1u32, SLOT_1)] {
        let options = EmitOptions::default().with_static_sampler_sites([StaticSamplerSite {
            block: sites[0].0,
            inst: sites[0].1,
            index,
            count: 2,
        }]);
        let module = emit_fragment_root_with_options(
            &program,
            &io,
            &root,
            &b,
            &ParamWidths::default(),
            options,
        )
        .expect("fragment helper-lane + WQM + StaticSamplerSite translates");
        dump_module(
            &format!("static_sampler_site_fragment_helper_wqm_{index}"),
            &module.words,
        );
        assert_all_decorations_defined(&module.words);

        for exclude in [false, true] {
            let mut mem = base_mem.clone();
            let mut images = WaveImages::default();
            images.sampled_2d_mips.insert(
                IMAGE_SLOT,
                vec![(4, 4, mip0.clone()), (2, 2, mip1.clone()), (1, 1, mip2.clone())],
            );
            let outputs = eval_spirv_stage_wave_images_with(
                &module.words,
                &push,
                &mut mem,
                &lane_inputs,
                &mut images,
                FragmentSimConfig {
                    helper_mask: 0b0010, // lane 1 is a helper invocation
                    exclude_helpers_from_ballot_shuffle: exclude,
                },
            );
            // Helper lane 1 computed its WQM sample into mip0[1], and active
            // lanes 0, 2, 3 read helper lane 1's channel 0 via `fi=1` DPP!
            let want_coords = [(0u32, 0u32), (1, 0), (0, 1), (1, 1)];
            assert_eq!(
                images.samples,
                (0..4usize)
                    .map(|lane| (lane, IMAGE_SLOT, want_sampler, want_coords[lane].0, want_coords[lane].1))
                    .collect::<Vec<_>>(),
                "index={index} exclude={exclude}: all 4 quad lanes sampled slot {want_sampler}"
            );
            let lane_texel = [0usize, 1, 4, 5];
            for lane in [0usize, 2, 3] {
                let got: [u32; 4] =
                    std::array::from_fn(|c| mem[&(OUT + lane as u64 * 16 + c as u64 * 4)]);
                assert_eq!(
                    got,
                    [
                        mip0[1][0],
                        mip0[lane_texel[lane]][1],
                        mip0[lane_texel[lane]][2],
                        mip0[lane_texel[lane]][3],
                    ],
                    "index={index} exclude={exclude} active lane {lane}"
                );
            }
            // Helper lane 1 is masked off at entry_exec, so it preserves OLD_BITS.
            let helper_got: [u32; 4] = std::array::from_fn(|c| mem[&(OUT + 16 + c as u64 * 4)]);
            assert_eq!(helper_got, [OLD_BITS; 4], "helper lane 1 preserved");
            assert_eq!(
                outputs[&(30, 0)],
                vec![mip0[1][0], mip0[5][1], mip0[5][2], mip0[5][3]]
            );
        }
    }

    // 2. Narrowed implicit-LOD sample (`masked_implicit`) with lane-varying
    //    `s[8:11]` overridden by `StaticSamplerSite`: accepted, active lane 0
    //    samples, masked-off lanes 2..=3 keep OLD_BITS, helper lane 1 preserves!
    let mut nw = vec![
        sop1(0x04, 12, EXEC_LO),
        sop1(0x0A, EXEC_LO, EXEC_LO),
        vintrp(0, 4, 0, 0, 0),
        vintrp(1, 4, 0, 0, 1),
        vintrp(0, 5, 0, 1, 0),
        vintrp(1, 5, 0, 1, 1),
        vintrp(0, 11, 0, 2, 0),
        vintrp(1, 11, 0, 2, 1),
    ];
    for reg in 6..10u32 {
        nw.extend(v_mov_lit(reg, OLD_BITS));
    }
    nw.push(sop2(0x0F, EXEC_LO, EXEC_LO, 12)); // s_and_b64 exec, exec, s[12:13]
    nw.extend([0x7C28_0AFF, 0.25f32.to_bits()]); // v_cmpx_gt_f32 exec, 0.25, v5 (v < 0.25: lanes 0, 1)
    nw.push(sop1(0x04, 8, EXEC_LO)); // s_mov_b64 s[8:9], exec (lane-varying!)
    nw.extend(mimg(IMAGE_SAMPLE, 6, 4, 0, 8));
    nw.push(sop1(0x04, EXEC_LO, 12));
    nw.push(0x7E16_0F0B); // v_cvt_u32_f32 v11, v11
    nw.extend(mubuf_word(BUFFER_STORE_DWORDX4, 6, 11, 16, 0, true));
    nw.extend(exp_inst(0, 0xF, 6, 7, 8, 9, false, true, true));
    nw.push(0xBF81_0000);
    let nprog = build(&nw, false);
    let nsites = find_inst_sites(&nprog, "image_sample");
    let nio = Io {
        inputs: vec![
            (
                nprog.inputs.iter().find(|&&(r, _)| r == Reg::V(0)).unwrap().1,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 0,
                },
            ),
            (
                nprog.inputs.iter().find(|&&(r, _)| r == Reg::V(1)).unwrap().1,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 1,
                },
            ),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    for (index, want_sampler) in [(0u32, SLOT_0), (1u32, SLOT_1)] {
        let nopts = EmitOptions::default().with_static_sampler_sites([StaticSamplerSite {
            block: nsites[0].0,
            inst: nsites[0].1,
            index,
            count: 2,
        }]);
        let nmod = emit_fragment_root_with_options(
            &nprog,
            &nio,
            &root,
            &b,
            &ParamWidths::default(),
            nopts,
        )
        .expect("fragment narrowed implicit sample with StaticSamplerSite translates");
        dump_module(
            &format!("static_sampler_site_fragment_masked_implicit_{index}"),
            &nmod.words,
        );

        for exclude in [false, true] {
            let mut mem = base_mem.clone();
            let mut images = WaveImages::default();
            images.sampled_2d_mips.insert(
                IMAGE_SLOT,
                vec![(4, 4, mip0.clone()), (2, 2, mip1.clone()), (1, 1, mip2.clone())],
            );
            let outputs = eval_spirv_stage_wave_images_with(
                &nmod.words,
                &push,
                &mut mem,
                &lane_inputs,
                &mut images,
                FragmentSimConfig {
                    helper_mask: 0b0010,
                    exclude_helpers_from_ballot_shuffle: exclude,
                },
            );
            assert!(
                images.samples.iter().all(|&(_, img, smp, _, _)| img == IMAGE_SLOT && smp == want_sampler),
                "masked_implicit index={index} exclude={exclude}: samples={:?}",
                images.samples
            );
            assert!(
                images.samples.iter().any(|&(l, _, _, x, y)| l == 0 && x == 0 && y == 0),
                "lane 0 sampled texel (0, 0)"
            );
            let lane0: [u32; 4] = std::array::from_fn(|c| mem[&(OUT + c as u64 * 4)]);
            assert_eq!(lane0, mip0[0], "lane 0 got sampled texel");
            for lane in [1usize, 2, 3] {
                let got: [u32; 4] =
                    std::array::from_fn(|c| mem[&(OUT + lane as u64 * 16 + c as u64 * 4)]);
                assert_eq!(got, [OLD_BITS; 4], "masked/helper lane {lane} kept OLD_BITS");
            }
            assert_eq!(outputs[&(30, 0)], vec![OLD_BITS; 4]);
        }
    }
}

#[test]
fn static_sampler_site_vertex_and_mesh() {
    let mut mem = std::collections::BTreeMap::new();
    mem.insert(SAMPLERS, SLOT_0);
    mem.insert(SAMPLERS + 16, SLOT_1);

    // 1. Vertex shader: two `image_sample_lz` sites sharing reused `s[8..12]`
    //    (`s_add_u32 s14, s8, s9`), exporting site 0 -> `pos0` and site 1 -> `param0`.
    let mut vw = vec![s_add_u32(14, 8, 9)];
    vw.extend(v_mov_lit(0, 0.125f32.to_bits()));
    vw.extend(v_mov_lit(1, 0.125f32.to_bits()));
    vw.extend(mimg(IMAGE_SAMPLE_LZ, 4, 0, 0, 8)); // site 0 -> (0, 0)
    vw.extend(v_mov_lit(2, 0.625f32.to_bits()));
    vw.extend(v_mov_lit(3, 0.375f32.to_bits()));
    vw.extend(mimg(IMAGE_SAMPLE_LZ, 8, 2, 0, 8)); // site 1 -> (2, 1)
    vw.extend(exp_inst(12, 0xF, 4, 5, 6, 7, false, false, false));
    vw.extend(exp_inst(32, 0xF, 8, 9, 10, 11, false, true, false));
    vw.push(0xBF81_0000);
    let vprog = build(&vw, false);
    let vsites = find_inst_sites(&vprog, "image_sample_lz");
    assert_eq!(vsites.len(), 2);
    let vroot = RootBlock::layout(&[RootShape::Constants(12)], true).expect("vroot");
    let vb: Vec<(u8, SgprBinding)> = (0..12u8)
        .map(|s| (s, SgprBinding::Constant { field: 0, dword: u32::from(s) }))
        .collect();
    let vpush = vec![
        IMAGE_SLOT,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        SAMPLERS as u32,
        (SAMPLERS >> 32) as u32,
    ];
    let want_v0 = image(IMAGE_SLOT).2[0];
    let want_v1 = image(IMAGE_SLOT).2[1 * 4 + 2];
    for (idx0, idx1, s0, s1) in [(0u32, 1u32, SLOT_0, SLOT_1), (1, 0, SLOT_1, SLOT_0)] {
        let vopts = EmitOptions::default().with_static_sampler_sites([
            StaticSamplerSite {
                block: vsites[0].0,
                inst: vsites[0].1,
                index: idx0,
                count: 2,
            },
            StaticSamplerSite {
                block: vsites[1].0,
                inst: vsites[1].1,
                index: idx1,
                count: 2,
            },
        ]);
        let vmod = emit_vertex_root_with_options(
            &vprog,
            &no_io(),
            &vroot,
            &vb,
            VertexOptions::default(),
            &ParamWidths::default(),
            vopts,
        )
        .expect("vertex StaticSamplerSite translates");
        dump_module(
            &format!("static_sampler_site_vertex_{idx0}_{idx1}"),
            &vmod.words,
        );

        let mut images = WaveImages::default();
        images.sampled_2d.insert(IMAGE_SLOT, image(IMAGE_SLOT));
        let outputs =
            eval_spirv_stage_wave_images(&vmod.words, &vpush, &mut mem, &[vec![]], &mut images);
        assert_eq!(
            images.samples,
            [(0, IMAGE_SLOT, s0, 0, 0), (0, IMAGE_SLOT, s1, 2, 1)]
        );
        assert_eq!(outputs[&(11, 0)], want_v0);
        assert_eq!(outputs[&(30, 0)], want_v1);
    }

    // 2. Mesh shader with `s_sendmsg 9` + two `image_sample_lz` sites sharing
    //    reused `s[8..12]`, exporting `pos0` and `param0` + `prim`.
    let mut mw = vec![
        sop1(3, 124, 12), // s_mov_b32 m0, s12
        0xBF90_0009,      // s_sendmsg 9
        0xD765_0001,      // v_mbcnt_lo_u32_b32 v1, -1, 0
        (128 << 9) | 193,
        s_add_u32(14, 8, 9),
    ];
    mw.extend(v_mov_lit(2, 0.125f32.to_bits()));
    mw.extend(v_mov_lit(3, 0.125f32.to_bits()));
    mw.extend(mimg(IMAGE_SAMPLE_LZ, 4, 2, 0, 8)); // site 0 -> (0, 0)
    mw.extend(v_mov_lit(12, 0.875f32.to_bits()));
    mw.extend(v_mov_lit(13, 0.625f32.to_bits()));
    mw.extend(mimg(IMAGE_SAMPLE_LZ, 8, 12, 0, 8)); // site 1 -> (3, 2)
    mw.extend(exp_inst(12, 0xF, 4, 5, 6, 7, false, false, false));
    mw.extend(exp_inst(32, 0xF, 8, 9, 10, 11, false, false, false));
    mw.extend(exp_inst(20, 0x1, 1, 0, 0, 0, false, false, false));
    mw.push(0xBF81_0000);
    let mprog = build(&mw, false);
    let msites = find_inst_sites(&mprog, "image_sample_lz");
    assert_eq!(msites.len(), 2);
    // Even Constants(14) avoids padding before `sampler_table` for `fill_push`.
    let mroot = RootBlock::layout(&[RootShape::Constants(14)], true).expect("mroot");
    let mb: Vec<(u8, SgprBinding)> = (0..14u8)
        .map(|s| (s, SgprBinding::Constant { field: 0, dword: u32::from(s) }))
        .collect();
    let shape = MeshShape {
        group_size: 32,
        max_vertices: 8,
        max_primitives: 4,
        topology: MeshTopology::Triangles,
        lds_bytes: 0,
    };
    let mpush = vec![
        IMAGE_SLOT,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        8 | (4 << 12), // V=8, P=4
        0,
        SAMPLERS as u32,
        (SAMPLERS >> 32) as u32,
    ];
    let want_m0 = image(IMAGE_SLOT).2[0];
    let want_m1 = image(IMAGE_SLOT).2[2 * 4 + 3];
    for (idx0, idx1, s0, s1) in [(0u32, 1u32, SLOT_0, SLOT_1), (1, 0, SLOT_1, SLOT_0)] {
        let mopts = EmitOptions::default().with_static_sampler_sites([
            StaticSamplerSite {
                block: msites[0].0,
                inst: msites[0].1,
                index: idx0,
                count: 2,
            },
            StaticSamplerSite {
                block: msites[1].0,
                inst: msites[1].1,
                index: idx1,
                count: 2,
            },
        ]);
        let mmod = emit_mesh_root_with_options(
            &mprog,
            &Io {
                inputs: Vec::new(),
                interps: Vec::new(),
                exports: Vec::<crate::io::Export>::new(),
                initialized_sgprs: None,
            },
            &mroot,
            &mb,
            shape,
            MeshOptions::default(),
            &ParamWidths::default(),
            mopts,
        )
        .expect("mesh StaticSamplerSite translates");
        dump_module(
            &format!("static_sampler_site_mesh_{idx0}_{idx1}"),
            &mmod.words,
        );

        let mut images = WaveImages::default();
        images.sampled_2d.insert(IMAGE_SLOT, image(IMAGE_SLOT));
        let outputs = eval_spirv_stage_wave_images(
            &mmod.words,
            &mpush,
            &mut mem,
            &vec![vec![]; 32],
            &mut images,
        );
        assert_eq!(outputs[&MESH_COUNTS_KEY], vec![8, 4]);
        for v in 0..8usize {
            assert_eq!(&outputs[&(11, 0)][4 * v..4 * v + 4], &want_m0);
            assert_eq!(&outputs[&(30, 0)][4 * v..4 * v + 4], &want_m1);
        }
        assert!(
            images.samples.iter().any(|&(l, img, smp, x, y)| l == 0 && img == IMAGE_SLOT && smp == s0 && x == 0 && y == 0),
            "mesh site 0 sampled slot {s0}"
        );
        assert!(
            images.samples.iter().any(|&(l, img, smp, x, y)| l == 0 && img == IMAGE_SLOT && smp == s1 && x == 3 && y == 2),
            "mesh site 1 sampled slot {s1}"
        );
        assert_eq!(images.samples.len(), 64);
    }
}

#[test]
fn static_sampler_site_float_only_guard_429() {
    let mut w = vec![
        v_mov_const(0, 240), // 0.5
        v_mov_const(1, 240), // 0.5
    ];
    w.extend(mimg(IMAGE_SAMPLE_LZ, 4, 0, 0, 8));
    w.push(v_mov_const(2, 128));
    w.extend(mubuf_word(BUFFER_STORE_DWORDX4, 4, 2, 8, 0, true)); // s[8:11] is BOTH sampler & UAV V#!
    w.push(0xBF81_0000);

    let program = build(&w, false);
    let sites = find_inst_sites(&program, "image_sample_lz");
    let root = RootBlock::layout(&[RootShape::Constants(8), RootShape::Descriptor], true).expect("root");
    let mut b: Vec<(u8, SgprBinding)> = (0..8u8)
        .map(|s| (s, SgprBinding::Constant { field: 0, dword: u32::from(s) }))
        .collect();
    b.extend((0..4).map(|d| (8 + d as u8, SgprBinding::Descriptor { field: 1, dword: d })));

    let emit_idx = |index: u32| {
        let opts = EmitOptions::default().with_static_sampler_sites([StaticSamplerSite {
            block: sites[0].0,
            inst: sites[0].1,
            index,
            count: 2,
        }]);
        emit_compute_root_with(&program, &no_io(), &root, &b, [1, 1, 1], 0, opts)
            .expect("translates")
    };
    let m_ok = emit_idx(0);
    let m_fo = emit_idx(1);
    dump_module("static_sampler_site_429_ok", &m_ok.words);
    dump_module("static_sampler_site_429_blocked", &m_fo.words);

    let mut mem = HashMap::new();
    put(&mut mem, SAMPLERS, &[SLOT_0, 0, 0, 0]);
    put(&mut mem, SAMPLERS + 16, &[SLOT_1, SAMPLER_FLOAT_ONLY, 0, 0]);
    let push = vec![
        2,              // T# word 0: slot 2
        0x14 << 20,     // T# word 1: FORMAT = 0x14 (R32Uint)
        0,
        0,
        0,
        0,
        0,
        0,
        OUT as u32,
        (OUT >> 32) as u32,
        16,
        0,
        SAMPLERS as u32,
        (SAMPLERS >> 32) as u32,
    ];
    let sampled_2d = HashMap::from([(2, (1, 1, vec![[111, 222, 333, 444]]))]);

    let mut env_ok = image_interp::Env {
        push: push.clone(),
        memory: mem.clone(),
        sampled_2d: sampled_2d.clone(),
        ..Default::default()
    };
    image_interp::run(&m_ok.words, &mut env_ok);
    assert_eq!(env_ok.sample_kinds, [(2, image_interp::ImageScalar::Uint)]);
    assert_eq!(
        [
            env_ok.memory[&OUT],
            env_ok.memory[&(OUT + 4)],
            env_ok.memory[&(OUT + 8)],
            env_ok.memory[&(OUT + 12)],
        ],
        [111, 222, 333, 444]
    );

    let mut env_fo = image_interp::Env {
        push,
        memory: mem,
        sampled_2d,
        ..Default::default()
    };
    image_interp::run(&m_fo.words, &mut env_fo);
    assert!(env_fo.sample_kinds.is_empty());
    assert_eq!(
        [
            env_fo.memory[&OUT],
            env_fo.memory[&(OUT + 4)],
            env_fo.memory[&(OUT + 8)],
            env_fo.memory[&(OUT + 12)],
        ],
        [0, 0, 0, 0]
    );
}

#[test]
fn static_sampler_site_refusals() {
    let mut w = vec![
        s_mov_sgpr(6, 4),
        s_mov_const(7, 128),
    ];
    w.extend(s_load(3, 24, 6, 0));
    w.push(v_mov_const(2, 240));
    w.push(v_mov_const(3, 240));
    w.extend(mimg(IMAGE_LOAD, 8, 2, 24, 0));
    w.extend(mimg(IMAGE_SAMPLE_LZ, 4, 2, 24, 32));
    w.push(0xBF81_0000);
    let program = build(&w, false);
    let sample_site = find_inst_sites(&program, "image_sample_lz")[0];
    let load_site = find_inst_sites(&program, "image_load")[0];

    let b = vec![
        (4, SgprBinding::TablePtr32 { field: 0, range: 0 }),
        (40, SgprBinding::Descriptor { field: 2, dword: 0 }),
        (41, SgprBinding::Descriptor { field: 2, dword: 1 }),
        (42, SgprBinding::Descriptor { field: 2, dword: 2 }),
        (43, SgprBinding::Descriptor { field: 2, dword: 3 }),
    ];
    let ok_site = StaticSamplerSite {
        block: sample_site.0,
        inst: sample_site.1,
        index: 0,
        count: 1,
    };
    let assert_refusal = |res: Result<SpirvModule, ShaderError>, expected: &'static str| {
        match res {
            Err(ShaderError::Unsupported { what, .. }) => assert_eq!(what, expected),
            Err(other) => panic!("expected Unsupported({expected:?}), got {other:?}"),
            Ok(_) => panic!("expected Unsupported({expected:?}), got Ok"),
        }
    };

    // 1. Legacy compute mode -> "sampler table"
    assert_refusal(
        emit_compute_with_options(
            &program,
            &no_io(),
            8,
            [1, 1, 1],
            0,
            EmitOptions::default().with_static_sampler_sites([ok_site]),
        ),
        "sampler table",
    );

    // 2. RootBlock without sampler_table -> "sampler table"
    assert_refusal(
        emit_compute_root_with(
            &program,
            &no_io(),
            &root_block(false),
            &b,
            [1, 1, 1],
            0,
            EmitOptions::default().with_static_sampler_sites([ok_site]),
        ),
        "sampler table",
    );

    // 3. index >= count -> "static sampler index"
    assert_refusal(
        emit_compute_root_with(
            &program,
            &no_io(),
            &root_block(true),
            &b,
            [1, 1, 1],
            0,
            EmitOptions::default().with_static_sampler_sites([StaticSamplerSite {
                index: 1,
                count: 1,
                ..ok_site
            }]),
        ),
        "static sampler index",
    );

    // 4. OOB block -> "static sampler site"
    assert_refusal(
        emit_compute_root_with(
            &program,
            &no_io(),
            &root_block(true),
            &b,
            [1, 1, 1],
            0,
            EmitOptions::default().with_static_sampler_sites([StaticSamplerSite {
                block: 99,
                ..ok_site
            }]),
        ),
        "static sampler site",
    );

    // 5. OOB inst -> "static sampler site"
    assert_refusal(
        emit_compute_root_with(
            &program,
            &no_io(),
            &root_block(true),
            &b,
            [1, 1, 1],
            0,
            EmitOptions::default().with_static_sampler_sites([StaticSamplerSite {
                inst: 99,
                ..ok_site
            }]),
        ),
        "static sampler site",
    );

    // 6. Non-sample op: s_mov_b32 (inst 0) and image_load -> "static sampler site"
    for bad_inst in [(0, 0), load_site] {
        assert_refusal(
            emit_compute_root_with(
                &program,
                &no_io(),
                &root_block(true),
                &b,
                [1, 1, 1],
                0,
                EmitOptions::default().with_static_sampler_sites([StaticSamplerSite {
                    block: bad_inst.0,
                    inst: bad_inst.1,
                    index: 0,
                    count: 1,
                }]),
            ),
            "static sampler site",
        );
    }

    // 7. Duplicate (block, inst) -> "duplicate static sampler site"
    assert_refusal(
        emit_compute_root_with(
            &program,
            &no_io(),
            &root_block(true),
            &b,
            [1, 1, 1],
            0,
            EmitOptions::default().with_static_sampler_sites([ok_site, ok_site]),
        ),
        "duplicate static sampler site",
    );

    // 8. Overlap with SgprBinding::StaticSampler -> "duplicate static sampler site"
    let mut b_conflict = b.clone();
    b_conflict.extend(static_group(32, 0, 1));
    assert_refusal(
        emit_compute_root_with(
            &program,
            &no_io(),
            &root_block(true),
            &b_conflict,
            [1, 1, 1],
            0,
            EmitOptions::default().with_static_sampler_sites([ok_site]),
        ),
        "duplicate static sampler site",
    );
}

#[test]
fn static_sampler_site_zero_diff_when_empty() {
    let program = build(&words(SLoad::Static), false);
    let root = root_block(true);
    let b = bindings(SLoad::Static);
    let base = emit_compute_root(&program, &no_io(), &root, &b, [1, 1, 1], 0).expect("base");
    let with_opts = emit_compute_root_with(
        &program,
        &no_io(),
        &root,
        &b,
        [1, 1, 1],
        0,
        EmitOptions::default(),
    )
    .expect("with_opts");
    assert_eq!(base.words, with_opts.words);
}

#[test]
fn a_sampler_table_at_address_zero_is_not_read() {
    let mut memory = memory();
    put(&mut memory, 0, &[SLOT_1, 0, 0, 0]);
    put(&mut memory, 16, &[SLOT_1, 0, 0, 0]);
    // The block `run` builds, with the sampler table address 0.
    let push = vec![
        RESOURCES as u32,
        (RESOURCES >> 32) as u32,
        0.25f32.to_bits(),
        0.25f32.to_bits(),
        0,
        0,
        0,
        0,
        OUT as u32,
        (OUT >> 32) as u32,
        64,
        0,
        0,
        0,
    ];
    let mut env = root_interp::Env {
        push,
        memory,
        sampled_2d: HashMap::from([(0, (1, 1, vec![[0; 4]])), (IMAGE_SLOT, image(IMAGE_SLOT))]),
        ..Default::default()
    };
    root_interp::run(&module(SLoad::Static), &mut env);
    assert!(
        env.loads.iter().all(|&address| address >= 0x1_0000),
        "loads near address 0: {:X?}",
        env.loads
    );
    assert!(!env.sampled_reads.is_empty());
    for &(_, sampler, _, _) in &env.sampled_reads {
        assert_eq!(sampler, 0);
    }
}
