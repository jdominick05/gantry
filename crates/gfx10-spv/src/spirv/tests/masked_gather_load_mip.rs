//! Issue #423 (extending RFC 0013 section 11.4): narrowed-EXEC
//! `image_gather4*` and `image_load_mip` with wave-uniform descriptors.
//!
//! Every accepted test executes the emitted SPIR-V module across a wave on
//! `eval_spirv_wave_images` / `eval_spirv_stage_wave_images`, asserting exact
//! gathered/loaded values on active lanes, exact preservation of old VGPR
//! values on masked-off lanes, and (for `image_load_mip`) clamped mip/texel
//! fetches; `dump_module` exports every module for `spirv-val --target-env
//! vulkan1.3`. Every refusal asserts its exact `ShaderError::Unsupported { what }`.

use super::heap_image::{BUFFER_STORE_DWORDX4, image, put, s_lshl, sentinel, t_record};
use super::root::{s_load_soffset, s_mov_const};
use super::*;
use crate::io::{Input, Io};
use crate::spirv::{HeapBinding, HeapKind, MeshOptions, MeshShape, MeshTopology, VertexOptions};
use std::collections::{BTreeMap, HashMap};

const S_ENDPGM: u32 = 0xBF81_0000;
const EXEC_LO: u32 = 126;
const M0: u32 = 124;

const HEAP: u64 = 0x0000_0001_0000_1000;
const SAMPLERS: u64 = 0x0000_0002_0000_2000;
const OUT: u64 = 0x0000_0004_0000_4000;
const RECORDS: u64 = 6;

const IMAGE_GATHER4: u32 = 0x040;
const IMAGE_GATHER4_LZ: u32 = 0x047;
const IMAGE_GATHER4_C_LZ: u32 = 0x04F;
const IMAGE_GATHER4_LZ_O: u32 = 0x057;
const IMAGE_LOAD_MIP: u32 = 0x001;

const S_MOV_B64_S2_EXEC: u32 = 0xBE82_047E;
const S_MOV_B64_S4_EXEC: u32 = 0xBE84_047E;
const S_MOV_B64_EXEC_S2: u32 = 0xBEFE_0402;
const S_ANDN2_WREXEC_B32_S4_S4: u32 = 0xBE84_4704;
const V_READFIRSTLANE_S6_V1: u32 = 0x7E0C_0501;
const V_CMPX_EQ_S6_V1: u32 = 0x7DA4_0206;

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn vop2_lit(op: u32, vdst: u32, vsrc1: u32, lit: u32) -> [u32; 2] {
    [(op << 25) | (vdst << 17) | (vsrc1 << 9) | 0xFF, lit]
}

const fn mimg_word0_op(opcode: u32, dim: u32, dmask: u32) -> u32 {
    0xF000_0000 | (opcode << 18) | (dim << 3) | (dmask << 8)
}

const fn mimg_word1(vdata: u8, vaddr: u8, rsrc: u8, sampler: Option<u8>) -> u32 {
    let smp = match sampler {
        Some(s) => ((s as u32) >> 2) << 21,
        None => 0,
    };
    (vaddr as u32) | ((vdata as u32) << 8) | (((rsrc as u32) >> 2) << 16) | smp
}

fn mov_lit(w: &mut Vec<u32>, vdst: u32, lit: u32) {
    w.extend([vop1(0x01, vdst, 0xFF), lit]);
}

fn fill_old_vgprs(w: &mut Vec<u32>, base: u32) {
    for k in base..base + 4 {
        mov_lit(w, k, 0xDEAD_0000 | k);
    }
}

fn old_texel(base: u32) -> [u32; 4] {
    [
        0xDEAD_0000 | base,
        0xDEAD_0000 | (base + 1),
        0xDEAD_0000 | (base + 2),
        0xDEAD_0000 | (base + 3),
    ]
}

fn store_v4_global(w: &mut Vec<u32>, lane_reg: u32, addr_reg: u32, vdata: u32, sbase: u32) {
    w.push(vop2(0x1A, addr_reg, 128 + 4, lane_reg)); // v_lshlrev_b32 addr, 4, lane
    for c in 0..4u32 {
        w.extend([0xDC70_8000, (sbase << 16) | ((vdata + c) << 8) | addr_reg]);
        if c < 3 {
            w.push(vop2(0x25, addr_reg, 128 + 4, addr_reg)); // v_add_nc_u32 addr, 4, addr
        }
    }
}

fn pack_offset(ox: i32, oy: i32) -> u32 {
    (ox as u32 & 0x3F) | ((oy as u32 & 0x3F) << 8)
}

fn root_constants_24() -> (RootBlock, Vec<(u8, SgprBinding)>) {
    let root = RootBlock::layout(&[RootShape::Constants(24)], false).expect("root");
    let bindings = (0..24u8)
        .map(|i| {
            (
                i,
                SgprBinding::Constant {
                    field: 0,
                    dword: u32::from(i),
                },
            )
        })
        .collect();
    (root, bindings)
}

fn stage_push_24(tex_slot: u32, smp_slot: u32, m0_val: u32) -> Vec<u32> {
    let mut push = vec![0u32; 24];
    push[8] = tex_slot;
    push[11] = 0x9000_0FAC;
    push[16] = smp_slot;
    push[20] = OUT as u32;
    push[21] = (OUT >> 32) as u32;
    push[22] = m0_val;
    push
}

fn sample_texels_4x4() -> Vec<[u32; 4]> {
    (0..16u32)
        .map(|idx| {
            let x = idx % 4;
            let y = idx / 4;
            let r = (0.1f32 * (idx as f32 + 1.0)).to_bits();
            let g = 0x2000_0000 | (y << 8) | x;
            let b = 0x3000_0000 | idx;
            let a = 0x4000_0000 | idx;
            [r, g, b, a]
        })
        .collect()
}

fn model_gather_2d(
    w: u32,
    h: u32,
    texels: &[[u32; 4]],
    u: f32,
    v: f32,
    ox: i32,
    oy: i32,
    comp: usize,
) -> [u32; 4] {
    let i = (u * w as f32 - 0.5).floor() as i32 + ox;
    let j = (v * h as f32 - 0.5).floor() as i32 + oy;
    let at = |x: i32, y: i32| {
        let cx = x.clamp(0, w as i32 - 1) as u32;
        let cy = y.clamp(0, h as i32 - 1) as u32;
        texels[(cy * w + cx) as usize][comp]
    };
    [at(i, j + 1), at(i + 1, j + 1), at(i + 1, j), at(i, j)]
}

fn model_gather_c_2d(w: u32, h: u32, texels: &[[u32; 4]], u: f32, v: f32, dref: f32) -> [u32; 4] {
    let i = (u * w as f32 - 0.5).floor() as i32;
    let j = (v * h as f32 - 0.5).floor() as i32;
    let at = |x: i32, y: i32| {
        let cx = x.clamp(0, w as i32 - 1) as u32;
        let cy = y.clamp(0, h as i32 - 1) as u32;
        let r = f32::from_bits(texels[(cy * w + cx) as usize][0]);
        if dref < r { 1.0f32 } else { 0.0f32 }.to_bits()
    };
    [at(i, j + 1), at(i + 1, j + 1), at(i + 1, j), at(i, j)]
}

fn read_out_texel(memory: &BTreeMap<u64, u32>, lane: usize) -> [u32; 4] {
    let base = OUT + (lane as u64) * 16;
    [
        memory.get(&base).copied().unwrap_or(0),
        memory.get(&(base + 4)).copied().unwrap_or(0),
        memory.get(&(base + 8)).copied().unwrap_or(0),
        memory.get(&(base + 12)).copied().unwrap_or(0),
    ]
}

fn input_of(program: &Program, reg: Reg) -> Value {
    program
        .inputs
        .iter()
        .find(|(r, _)| *r == reg)
        .map(|(_, v)| *v)
        .unwrap_or_else(|| panic!("missing input {reg:?}"))
}

#[derive(Clone, Copy)]
enum TestStage {
    Compute,
    Vertex,
    Mesh,
    Fragment,
}

fn masked_gather_stage_words(
    stage: TestStage,
    op: u32,
    dmask: u32,
    extra_reg: Option<u32>,
) -> Vec<u32> {
    let mut w = Vec::new();
    match stage {
        TestStage::Compute | TestStage::Vertex => {}
        TestStage::Mesh => {
            w.push(sop1(3, M0, 22)); // s_mov_b32 m0, s22
            w.push(0xBF90_0009); // s_sendmsg GS_ALLOC_REQ
            w.extend([0xD765_0000, 128 << 9 | 193]); // v_mbcnt_lo_u32_b32 v0, -1, 0
        }
        TestStage::Fragment => {
            w.push(vop1(0x07, 0, 256 + 0)); // v_cvt_u32_f32 v0, v0
        }
    }
    // u = (lane & 3) * 0.25 + 0.125; v = 0.25
    w.push(vop2(0x1B, 1, 128 + 3, 0)); // v_and_b32 v1, 3, v0
    w.push(vop1(0x06, 2, 256 + 1)); // v_cvt_f32_u32 v2, v1
    w.extend(vop2_lit(0x08, 2, 2, 0.25f32.to_bits())); // v_mul_f32 v2, 0.25, v2
    w.extend(vop2_lit(0x03, 2, 2, 0.125f32.to_bits())); // v_add_f32 v2, 0.125, v2
    mov_lit(&mut w, 3, 0.25f32.to_bits());
    if let Some(lit) = extra_reg {
        // extra_reg sits in v1 before (v2, v3) so vaddr=1 uses v[1:3].
        mov_lit(&mut w, 1, lit);
    }
    fill_old_vgprs(&mut w, 4);
    w.push(S_MOV_B64_S2_EXEC);
    w.push(0x7DA8_0084); // v_cmpx_gt_u32 exec, 4, v0 (lanes 0..3 active)
    let vaddr = if extra_reg.is_some() { 1 } else { 2 };
    w.extend([
        mimg_word0_op(op, 1, dmask),
        mimg_word1(4, vaddr, 8, Some(16)),
    ]);
    w.push(S_MOV_B64_EXEC_S2);
    store_v4_global(&mut w, 0, 8, 4, 20);
    if matches!(stage, TestStage::Mesh) {
        // Minimal mesh export so spirv-val validates a complete MeshEXT module.
        mov_lit(&mut w, 9, 0.0f32.to_bits());
        mov_lit(&mut w, 10, 1.0f32.to_bits());
        w.extend([
            0xF800_00CF,
            (10 << 24) | (9 << 16) | (9 << 8) | 9, // exp pos0 v9, v9, v9, v10
            0xF800_0141,
            0x0000_0000, // exp prim v0 (off)
        ]);
    }
    w.push(S_ENDPGM);
    w
}

#[test]
fn masked_image_gather4_lz_across_compute_vertex_mesh_and_fragment() {
    let texels = sample_texels_4x4();
    let (root, bindings) = root_constants_24();
    let push = stage_push_24(1, 2, 0);
    let stages = [
        (TestStage::Compute, "masked_gather4_lz_compute", 32usize),
        (TestStage::Vertex, "masked_gather4_lz_vertex", 32),
        (TestStage::Mesh, "masked_gather4_lz_mesh", 32),
        (TestStage::Fragment, "masked_gather4_lz_fragment", 8),
    ];
    for (stage, dump_name, lanes) in stages {
        let words = masked_gather_stage_words(stage, IMAGE_GATHER4_LZ, 0x2, None);
        let program = build(&words, false);
        let module = match stage {
            TestStage::Compute => emit_compute_root(
                &program,
                &thread_id_io(&program),
                &root,
                &bindings,
                [32, 1, 1],
                0,
            ),
            TestStage::Vertex => {
                let io = Io {
                    inputs: vec![(input_of(&program, Reg::V(0)), Input::VertexId)],
                    interps: Vec::new(),
                    exports: Vec::new(),
                    initialized_sgprs: None,
                };
                emit_vertex_root(&program, &io, &root, &bindings, VertexOptions::default())
            }
            TestStage::Mesh => {
                let shape = MeshShape {
                    group_size: 32,
                    max_vertices: 4,
                    max_primitives: 1,
                    topology: MeshTopology::Triangles,
                    lds_bytes: 0,
                };
                emit_mesh_root(
                    &program,
                    &no_io(),
                    &root,
                    &bindings,
                    shape,
                    MeshOptions::default(),
                )
            }
            TestStage::Fragment => {
                let io = Io {
                    inputs: vec![(input_of(&program, Reg::V(0)), Input::Position(0))],
                    interps: Vec::new(),
                    exports: Vec::new(),
                    initialized_sgprs: None,
                };
                emit_fragment_root(&program, &io, &root, &bindings)
            }
        }
        .unwrap_or_else(|e| panic!("{dump_name} failed: {e:?}"));
        dump_module(dump_name, &module.words);

        let mut images = WaveImages::default();
        images.sampled_2d.insert(1, (4, 4, texels.clone()));
        let mut memory = BTreeMap::new();
        match stage {
            TestStage::Compute => {
                eval_spirv_wave_images(&module.words, &push, lanes, &mut memory, &mut images);
            }
            TestStage::Vertex => {
                let lane_inputs: Vec<_> = (0..lanes)
                    .map(|l| vec![(11, 42, [l as u32, 0, 0, 0])])
                    .collect();
                eval_spirv_stage_wave_images(
                    &module.words,
                    &push,
                    &mut memory,
                    &lane_inputs,
                    &mut images,
                );
            }
            TestStage::Mesh => {
                let lane_inputs = vec![Vec::new(); lanes];
                eval_spirv_stage_wave_images(
                    &module.words,
                    &push,
                    &mut memory,
                    &lane_inputs,
                    &mut images,
                );
            }
            TestStage::Fragment => {
                let lane_inputs: Vec<_> = (0..lanes)
                    .map(|l| vec![(11, 15, [(l as f32).to_bits(), 0, 0, 0])])
                    .collect();
                eval_spirv_stage_wave_images(
                    &module.words,
                    &push,
                    &mut memory,
                    &lane_inputs,
                    &mut images,
                );
            }
        }
        for lane in 0..lanes {
            let got = read_out_texel(&memory, lane);
            if lane < 4 {
                let u = (lane & 3) as f32 * 0.25 + 0.125;
                let want = model_gather_2d(4, 4, &texels, u, 0.25, 0, 0, 1);
                assert_eq!(got, want, "{dump_name}: active lane {lane}");
            } else {
                assert_eq!(got, old_texel(4), "{dump_name}: inactive lane {lane}");
            }
        }
    }
}

#[test]
fn masked_image_gather4_lz_o_and_c_lz_preserve_inactive_lanes() {
    let texels = sample_texels_4x4();
    let (root, bindings) = root_constants_24();
    let push = stage_push_24(1, 2, 0);

    // 1. image_gather4_lz_o with constant offset (1, -1) in Compute and Fragment.
    let packed_off = pack_offset(1, -1);
    for (stage, dump_name, lanes) in [
        (TestStage::Compute, "masked_gather4_lz_o_compute", 32usize),
        (TestStage::Fragment, "masked_gather4_lz_o_fragment", 8usize),
    ] {
        let words = masked_gather_stage_words(stage, IMAGE_GATHER4_LZ_O, 0x1, Some(packed_off));
        let program = build(&words, false);
        let module = match stage {
            TestStage::Compute => emit_compute_root(
                &program,
                &thread_id_io(&program),
                &root,
                &bindings,
                [32, 1, 1],
                0,
            ),
            TestStage::Fragment => {
                let io = Io {
                    inputs: vec![(input_of(&program, Reg::V(0)), Input::Position(0))],
                    interps: Vec::new(),
                    exports: Vec::new(),
                    initialized_sgprs: None,
                };
                emit_fragment_root(&program, &io, &root, &bindings)
            }
            _ => unreachable!(),
        }
        .unwrap_or_else(|e| panic!("{dump_name}: {e:?}"));
        dump_module(dump_name, &module.words);

        let mut images = WaveImages::default();
        images.sampled_2d.insert(1, (4, 4, texels.clone()));
        let mut memory = BTreeMap::new();
        if matches!(stage, TestStage::Compute) {
            eval_spirv_wave_images(&module.words, &push, lanes, &mut memory, &mut images);
        } else {
            let lane_inputs: Vec<_> = (0..lanes)
                .map(|l| vec![(11, 15, [(l as f32).to_bits(), 0, 0, 0])])
                .collect();
            eval_spirv_stage_wave_images(
                &module.words,
                &push,
                &mut memory,
                &lane_inputs,
                &mut images,
            );
        }
        for lane in 0..lanes {
            let got = read_out_texel(&memory, lane);
            if lane < 4 {
                let u = (lane & 3) as f32 * 0.25 + 0.125;
                let want = model_gather_2d(4, 4, &texels, u, 0.25, 1, -1, 0);
                assert_eq!(got, want, "{dump_name}: active lane {lane}");
            } else {
                assert_eq!(got, old_texel(4), "{dump_name}: inactive lane {lane}");
            }
        }
    }

    // 2. image_gather4_c_lz with dref = 0.5 in Compute and Fragment.
    let dref = 0.5f32;
    for (stage, dump_name, lanes) in [
        (TestStage::Compute, "masked_gather4_c_lz_compute", 32usize),
        (TestStage::Fragment, "masked_gather4_c_lz_fragment", 8usize),
    ] {
        let words = masked_gather_stage_words(stage, IMAGE_GATHER4_C_LZ, 0x1, Some(dref.to_bits()));
        let program = build(&words, false);
        let module = match stage {
            TestStage::Compute => emit_compute_root(
                &program,
                &thread_id_io(&program),
                &root,
                &bindings,
                [32, 1, 1],
                0,
            ),
            TestStage::Fragment => {
                let io = Io {
                    inputs: vec![(input_of(&program, Reg::V(0)), Input::Position(0))],
                    interps: Vec::new(),
                    exports: Vec::new(),
                    initialized_sgprs: None,
                };
                emit_fragment_root(&program, &io, &root, &bindings)
            }
            _ => unreachable!(),
        }
        .unwrap_or_else(|e| panic!("{dump_name}: {e:?}"));
        dump_module(dump_name, &module.words);

        let mut images = WaveImages::default();
        images.sampled_2d.insert(1, (4, 4, texels.clone()));
        let mut memory = BTreeMap::new();
        if matches!(stage, TestStage::Compute) {
            eval_spirv_wave_images(&module.words, &push, lanes, &mut memory, &mut images);
        } else {
            let lane_inputs: Vec<_> = (0..lanes)
                .map(|l| vec![(11, 15, [(l as f32).to_bits(), 0, 0, 0])])
                .collect();
            eval_spirv_stage_wave_images(
                &module.words,
                &push,
                &mut memory,
                &lane_inputs,
                &mut images,
            );
        }
        for lane in 0..lanes {
            let got = read_out_texel(&memory, lane);
            if lane < 4 {
                let u = (lane & 3) as f32 * 0.25 + 0.125;
                let want = model_gather_c_2d(4, 4, &texels, u, 0.25, dref);
                assert_eq!(got, want, "{dump_name}: active lane {lane}");
            } else {
                assert_eq!(got, old_texel(4), "{dump_name}: inactive lane {lane}");
            }
        }
    }
}

#[test]
fn masked_image_gather4_lz_with_static_sampler_and_waterfall() {
    // 1. Static sampler s[16:19] + narrowed-EXEC image_gather4_lz.
    let texels = sample_texels_4x4();
    let root_static = RootBlock::layout(&[RootShape::Constants(22)], true).expect("static root");
    let mut bindings_static: Vec<(u8, SgprBinding)> = (0..22u8)
        .map(|i| {
            (
                i,
                SgprBinding::Constant {
                    field: 0,
                    dword: u32::from(i),
                },
            )
        })
        .collect();
    for d in 0..4u8 {
        bindings_static.retain(|&(s, _)| s != 16 + d);
        bindings_static.push((
            16 + d,
            SgprBinding::StaticSampler {
                index: 0,
                count: 1,
                dword: u32::from(d),
            },
        ));
    }
    let words = masked_gather_stage_words(TestStage::Compute, IMAGE_GATHER4_LZ, 0x2, None);
    let program = build(&words, false);
    let mod_static = emit_compute_root(
        &program,
        &thread_id_io(&program),
        &root_static,
        &bindings_static,
        [32, 1, 1],
        0,
    )
    .expect("masked gather4 with static sampler translates");
    dump_module("masked_gather4_lz_static_sampler", &mod_static.words);

    let mut push_static = vec![0u32; 24];
    push_static[8] = 1;
    push_static[11] = 0x9000_0FAC;
    push_static[20] = OUT as u32;
    push_static[21] = (OUT >> 32) as u32;
    push_static[22] = SAMPLERS as u32;
    push_static[23] = (SAMPLERS >> 32) as u32;
    let mut memory = BTreeMap::new();
    memory.insert(SAMPLERS, 5);
    let mut images = WaveImages::default();
    images.sampled_2d.insert(1, (4, 4, texels.clone()));
    eval_spirv_wave_images(
        &mod_static.words,
        &push_static,
        32,
        &mut memory,
        &mut images,
    );
    for lane in 0..32 {
        let got = read_out_texel(&memory, lane);
        if lane < 4 {
            let u = (lane & 3) as f32 * 0.25 + 0.125;
            assert_eq!(got, model_gather_2d(4, 4, &texels, u, 0.25, 0, 0, 1));
        } else {
            assert_eq!(got, old_texel(4));
        }
    }
    assert!(images.samples.iter().all(|&(_, _, smp, _, _)| smp == 5));

    // 2. Full waterfall loop around image_gather4_lz through a resource heap.
    let mut wf = vec![
        s_mov_const(9, 128),  // heap high
        s_mov_const(11, 128), // sampler heap high
        0x3602_0087,          // v_and_b32 v1, 7, v0
        0x3410_0084,          // v_lshlrev_b32 v8, 4, v0
        s_lshl(12, 16, 4),    // sampler index = root constant s16 * 16
    ];
    wf.extend(s_load_soffset(2, 32, 10, 12));
    mov_lit(&mut wf, 2, 0.375f32.to_bits());
    mov_lit(&mut wf, 3, 0.375f32.to_bits());
    fill_old_vgprs(&mut wf, 4);
    wf.extend([S_MOV_B64_S2_EXEC, S_MOV_B64_S4_EXEC]);
    let top = wf.len();
    wf.push(V_READFIRSTLANE_S6_V1);
    wf.push(V_CMPX_EQ_S6_V1);
    wf.push(s_lshl(7, 6, 5));
    wf.extend(s_load_soffset(3, 24, 8, 7));
    wf.extend([
        mimg_word0_op(IMAGE_GATHER4_LZ, 1, 0x2),
        mimg_word1(4, 2, 24, Some(32)),
    ]);
    wf.push(S_ANDN2_WREXEC_B32_S4_S4);
    let here = wf.len();
    let back = (top as i32 - (here as i32 + 1)) as u16 as u32;
    wf.push(0xBF89_0000 | back); // s_cbranch_execnz top
    wf.push(S_MOV_B64_EXEC_S2);
    wf.extend(mubuf_word(BUFFER_STORE_DWORDX4, 4, 8, 40, 0, true));
    wf.push(S_ENDPGM);

    let wf_prog = build(&wf, false);
    let wf_root = RootBlock::layout(
        &[
            RootShape::Heap(HeapKind::Resource),
            RootShape::Heap(HeapKind::Sampler),
            RootShape::Constants(1),
            RootShape::Descriptor,
        ],
        false,
    )
    .expect("wf root");
    let wf_bindings = [
        (8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 })),
        (10, SgprBinding::Heap(HeapBinding::Ptr32 { field: 1 })),
        (16, SgprBinding::Constant { field: 2, dword: 0 }),
        (40, SgprBinding::Descriptor { field: 3, dword: 0 }),
        (41, SgprBinding::Descriptor { field: 3, dword: 1 }),
        (42, SgprBinding::Descriptor { field: 3, dword: 2 }),
        (43, SgprBinding::Descriptor { field: 3, dword: 3 }),
    ];
    let mod_wf = emit_compute_root(
        &wf_prog,
        &thread_id_io(&wf_prog),
        &wf_root,
        &wf_bindings,
        [32, 1, 1],
        0,
    )
    .expect("waterfall gather4_lz translates");
    dump_module("masked_gather4_lz_waterfall", &mod_wf.words);

    let mut mem_wf = BTreeMap::new();
    let mut heap_map = HashMap::new();
    let mut wf_images = WaveImages::default();
    wf_images.sampled_2d.insert(0, sentinel());
    for i in 0..4u64 {
        let slot = 10 + i as u32;
        put(&mut heap_map, HEAP + 32 * i, &t_record(slot, 4, 4));
        wf_images.sampled_2d.insert(slot, image(slot));
    }
    put(&mut heap_map, SAMPLERS, &[3, 0, 0, 0]);
    for (k, v) in heap_map {
        mem_wf.insert(k, v);
    }
    let wf_push = vec![
        HEAP as u32,
        (HEAP >> 32) as u32,
        (RECORDS * 32) as u32,
        0,
        SAMPLERS as u32,
        (SAMPLERS >> 32) as u32,
        16,
        0,
        0, // sampler_index = 0
        OUT as u32,
        (OUT >> 32) as u32,
        512,
        0,
    ];
    eval_spirv_wave_images(&mod_wf.words, &wf_push, 32, &mut mem_wf, &mut wf_images);
    for lane in 0..32u64 {
        let idx = lane & 7;
        let slot = if idx < 4 { 10 + idx as u32 } else { 0 };
        let want = if slot == 0 {
            [0; 4]
        } else {
            let (w, h, tx) = &wf_images.sampled_2d[&slot];
            model_gather_2d(*w, *h, tx, 0.375, 0.375, 0, 0, 1)
        };
        assert_eq!(
            read_out_texel(&mem_wf, lane as usize),
            want,
            "waterfall lane {lane}"
        );
    }
}

#[test]
fn masked_image_load_mip_clamps_bounds_and_preserves_inactive_lanes() {
    // Only lanes 0..3 stay active and read mip 1 of a 4x4->2x2 chain at (lane%2, lane/2, mip=1);
    // masked-off lanes 4..31 pass out-of-bounds coords (x=1000, y=1000, mip=99) yet fetch
    // only within bounds and keep their OLD destination registers.
    let mut w = vec![
        vop2(0x1B, 1, 128 + 1, 0), // v1 = lane & 1 (x for active)
        vop2(0x16, 2, 128 + 1, 0), // v2 = lane >> 1 (y for active)
        vop2(0x1B, 2, 128 + 1, 2), // v2 = (lane >> 1) & 1
    ];
    mov_lit(&mut w, 3, 1); // v3 = mip 1
    // Corrupt coordinates/mip for lanes >= 4:
    w.push(S_MOV_B64_S2_EXEC);
    w.push(0x7DA6_0084); // v_cmpx_le_u32 exec, 4, v0 (lanes 4..31)
    mov_lit(&mut w, 1, 1000);
    mov_lit(&mut w, 2, 1000);
    mov_lit(&mut w, 3, 99);
    w.push(S_MOV_B64_EXEC_S2);

    fill_old_vgprs(&mut w, 4);
    w.push(S_MOV_B64_S2_EXEC);
    w.push(0x7DA8_0084); // v_cmpx_gt_u32 exec, 4, v0 (only lanes 0..3 active)
    w.extend([
        mimg_word0_op(IMAGE_LOAD_MIP, 1, 0xF),
        mimg_word1(4, 1, 8, None), // v[4:7], v[1:3], s[8:15]
    ]);
    w.push(S_MOV_B64_EXEC_S2);
    store_v4_global(&mut w, 0, 8, 4, 20);
    w.push(S_ENDPGM);

    let (root, bindings) = root_constants_24();
    let push = stage_push_24(1, 0, 0);
    let program = build(&w, false);
    let module = emit_compute_root(
        &program,
        &thread_id_io(&program),
        &root,
        &bindings,
        [32, 1, 1],
        0,
    )
    .expect("masked image_load_mip with wave-uniform rsrc translates");
    dump_module("masked_image_load_mip_clamped", &module.words);

    let mip0 = vec![[0x1000, 0x1001, 0x1002, 0x1003]; 16];
    let mip1 = vec![
        [0x2100, 0x2101, 0x2102, 0x2103],
        [0x2200, 0x2201, 0x2202, 0x2203],
        [0x2300, 0x2301, 0x2302, 0x2303],
        [0x2400, 0x2401, 0x2402, 0x2403],
    ];
    let mut images = WaveImages::default();
    images
        .sampled_2d_mips
        .insert(1, vec![(4, 4, mip0), (2, 2, mip1.clone())]);
    let mut memory = BTreeMap::new();
    eval_spirv_wave_images(&module.words, &push, 32, &mut memory, &mut images);

    for lane in 0..32 {
        let got = read_out_texel(&memory, lane);
        if lane < 4 {
            assert_eq!(got, mip1[lane], "active lane {lane}");
        } else {
            assert_eq!(got, old_texel(4), "inactive lane {lane} kept OLD");
        }
    }
    assert!(
        images
            .fetches
            .iter()
            .all(|&(_, slot, x, y)| slot == 1 && x < 2 && y < 2),
        "all fetches stayed within mip 1 bounds: {:?}",
        images.fetches
    );

    // Also test a waterfall loop around image_load_mip.
    let mut wf = vec![
        s_mov_const(9, 128),
        0x3602_0087,               // v_and_b32 v1, 7, v0
        0x3410_0084,               // v_lshlrev_b32 v8, 4, v0
        vop2(0x1B, 2, 128 + 1, 0), // v2 = lane & 1
        vop2(0x16, 3, 128 + 1, 0),
        vop2(0x1B, 3, 128 + 1, 3), // v3 = (lane >> 1) & 1
    ];
    mov_lit(&mut wf, 4, 1); // v4 = mip 1
    fill_old_vgprs(&mut wf, 12);
    wf.extend([S_MOV_B64_S2_EXEC, S_MOV_B64_S4_EXEC]);
    let top = wf.len();
    wf.push(V_READFIRSTLANE_S6_V1);
    wf.push(V_CMPX_EQ_S6_V1);
    wf.push(s_lshl(7, 6, 5));
    wf.extend(s_load_soffset(3, 24, 8, 7));
    wf.extend([
        mimg_word0_op(IMAGE_LOAD_MIP, 1, 0xF),
        mimg_word1(12, 2, 24, None), // v[12:15], v[2:4], s[24:31]
    ]);
    wf.push(S_ANDN2_WREXEC_B32_S4_S4);
    let here = wf.len();
    let back = (top as i32 - (here as i32 + 1)) as u16 as u32;
    wf.push(0xBF89_0000 | back);
    wf.push(S_MOV_B64_EXEC_S2);
    wf.extend(mubuf_word(BUFFER_STORE_DWORDX4, 12, 8, 40, 0, true));
    wf.push(S_ENDPGM);

    let wf_root = RootBlock::layout(
        &[RootShape::Heap(HeapKind::Resource), RootShape::Descriptor],
        false,
    )
    .expect("wf root");
    let wf_bindings = [
        (8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 })),
        (40, SgprBinding::Descriptor { field: 1, dword: 0 }),
        (41, SgprBinding::Descriptor { field: 1, dword: 1 }),
        (42, SgprBinding::Descriptor { field: 1, dword: 2 }),
        (43, SgprBinding::Descriptor { field: 1, dword: 3 }),
    ];
    let wf_prog = build(&wf, false);
    let mod_wf = emit_compute_root(
        &wf_prog,
        &thread_id_io(&wf_prog),
        &wf_root,
        &wf_bindings,
        [32, 1, 1],
        0,
    )
    .expect("waterfall image_load_mip translates");
    dump_module("masked_image_load_mip_waterfall", &mod_wf.words);

    let mut mem_wf = BTreeMap::new();
    let mut heap_map = HashMap::new();
    let mut wf_images = WaveImages::default();
    wf_images
        .sampled_2d_mips
        .insert(0, vec![(1, 1, vec![[0; 4]])]);
    for i in 0..4u32 {
        let slot = 10 + i;
        put(
            &mut heap_map,
            HEAP + 32 * u64::from(i),
            &t_record(slot, 4, 4),
        );
        let m0 = vec![[0; 4]; 16];
        let m1 = (0..4u32).map(|k| [slot * 100 + k, 1, 2, 3]).collect();
        wf_images
            .sampled_2d_mips
            .insert(slot, vec![(4, 4, m0), (2, 2, m1)]);
    }
    for (k, v) in heap_map {
        mem_wf.insert(k, v);
    }
    let wf_push = vec![
        HEAP as u32,
        (HEAP >> 32) as u32,
        (RECORDS * 32) as u32,
        0,
        OUT as u32,
        (OUT >> 32) as u32,
        512,
        0,
    ];
    eval_spirv_wave_images(&mod_wf.words, &wf_push, 32, &mut mem_wf, &mut wf_images);
    for lane in 0..32u32 {
        let idx = lane & 7;
        let want = if idx < 4 {
            let slot = 10 + idx;
            let k = ((lane >> 1) & 1) * 2 + (lane & 1);
            [slot * 100 + k, 1, 2, 3]
        } else {
            [0; 4]
        };
        assert_eq!(
            read_out_texel(&mem_wf, lane as usize),
            want,
            "wf mip lane {lane}"
        );
    }
}

#[test]
fn masked_gather4_and_load_mip_refuse_by_exact_name() {
    let assert_compute_refusal = |words: &[u32], expected: &'static str| {
        let program = build(words, false);
        let err = emit_compute(&program, &no_io(), 24, [32, 1, 1]).unwrap_err();
        assert!(
            matches!(err, ShaderError::Unsupported { what, .. } if what == expected),
            "expected {expected:?}, got {err:?}"
        );
    };

    // 1. Narrowed-EXEC image_gather4_lz with lane-varying rsrc (saved mask lands in s[8:9]) -> "masked image sample"
    assert_compute_refusal(
        &[
            vop1(0x01, 2, 128), // v_mov_b32 v2, 0
            vop1(0x01, 3, 128), // v_mov_b32 v3, 0
            0x7D88_0088,        // v_cmp_gt_u32 vcc, 8, v0
            0xBE88_246A,        // s_and_saveexec_b64 s[8:9], vcc
            mimg_word0_op(IMAGE_GATHER4_LZ, 1, 0x1),
            mimg_word1(4, 2, 8, Some(16)),
            S_ENDPGM,
        ],
        "masked image sample",
    );

    // 2. Narrowed-EXEC image_gather4_lz with lane-varying sampler (saved mask lands in s[16:17]) -> "masked image sample"
    assert_compute_refusal(
        &[
            vop1(0x01, 2, 128),
            vop1(0x01, 3, 128),
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0
            0xBE90_246A, // s_and_saveexec_b64 s[16:17], vcc
            mimg_word0_op(IMAGE_GATHER4_LZ, 1, 0x1),
            mimg_word1(4, 2, 8, Some(16)),
            S_ENDPGM,
        ],
        "masked image sample",
    );

    // 3. Fragment image_gather4 (without _lz) -> "image_gather4 implicit lod" (both entry EXEC and narrowed EXEC)
    let (root, bindings) = root_constants_24();
    for narrowed in [false, true] {
        let mut w = vec![vop1(0x01, 2, 128), vop1(0x01, 3, 128)];
        if narrowed {
            w.push(0x7DA8_0084); // v_cmpx_gt_u32 exec, 4, v0
        }
        w.extend([
            mimg_word0_op(IMAGE_GATHER4, 1, 0x1),
            mimg_word1(4, 2, 8, Some(16)),
            S_ENDPGM,
        ]);
        let err = emit_fragment_root(&build(&w, false), &no_io(), &root, &bindings).unwrap_err();
        assert!(
            matches!(
                err,
                ShaderError::Unsupported {
                    what: "image_gather4 implicit lod",
                    ..
                }
            ),
            "narrowed={narrowed}: expected \"image_gather4 implicit lod\", got {err:?}"
        );
    }

    // 4. Narrowed-EXEC image_load_mip with lane-varying rsrc -> "masked image load"
    assert_compute_refusal(
        &[
            vop1(0x01, 1, 128),
            vop1(0x01, 2, 128),
            vop1(0x01, 3, 128),
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0
            0xBE88_246A, // s_and_saveexec_b64 s[8:9], vcc
            mimg_word0_op(IMAGE_LOAD_MIP, 1, 0xF),
            mimg_word1(4, 1, 8, None),
            S_ENDPGM,
        ],
        "masked image load",
    );
}

#[test]
fn masked_image_gather4_lz_waterfall_with_static_sampler_site() {
    // Waterfall loop around `image_gather4_lz` whose `s[32:35]` sampler operand
    // holds a lane-varying mask (`s_mov_b64 s[32:33], exec`) overridden by
    // `StaticSamplerSite`: translates, validates, and executes bit-exact,
    // while lane-varying `rsrc` is still refused as `"masked image sample"`.
    let mut wf = vec![
        s_mov_const(9, 128), // heap high
        0x3602_0087,         // v_and_b32 v1, 7, v0
        0x3410_0084,         // v_lshlrev_b32 v8, 4, v0
    ];
    mov_lit(&mut wf, 2, 0.375f32.to_bits());
    mov_lit(&mut wf, 3, 0.375f32.to_bits());
    fill_old_vgprs(&mut wf, 4);
    wf.extend([S_MOV_B64_S2_EXEC, S_MOV_B64_S4_EXEC]);
    let top = wf.len();
    wf.push(V_READFIRSTLANE_S6_V1);
    wf.push(V_CMPX_EQ_S6_V1);
    wf.push(s_lshl(7, 6, 5));
    wf.extend(s_load_soffset(3, 24, 8, 7));
    wf.push(sop1(0x04, 32, EXEC_LO)); // s_mov_b64 s[32:33], exec (lane-varying & reused!)
    wf.extend([
        mimg_word0_op(IMAGE_GATHER4_LZ, 1, 0x2),
        mimg_word1(4, 2, 24, Some(32)),
    ]);
    wf.push(S_ANDN2_WREXEC_B32_S4_S4);
    let here = wf.len();
    let back = (top as i32 - (here as i32 + 1)) as u16 as u32;
    wf.push(0xBF89_0000 | back); // s_cbranch_execnz top
    wf.push(S_MOV_B64_EXEC_S2);
    wf.extend(mubuf_word(BUFFER_STORE_DWORDX4, 4, 8, 40, 0, true));
    wf.push(S_ENDPGM);

    let wf_prog = build(&wf, false);
    let (site_block, site_inst) = wf_prog
        .blocks
        .iter()
        .enumerate()
        .find_map(|(bi, b)| {
            b.insts
                .iter()
                .position(|i| i.name() == "image_gather4_lz")
                .map(|ii| (bi, ii))
        })
        .expect("gather4 site");
    let wf_root = RootBlock::layout(
        &[
            RootShape::Heap(HeapKind::Resource),
            RootShape::Descriptor,
        ],
        true,
    )
    .expect("wf root");
    let wf_bindings = [
        (8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 })),
        (40, SgprBinding::Descriptor { field: 1, dword: 0 }),
        (41, SgprBinding::Descriptor { field: 1, dword: 1 }),
        (42, SgprBinding::Descriptor { field: 1, dword: 2 }),
        (43, SgprBinding::Descriptor { field: 1, dword: 3 }),
    ];
    let options = EmitOptions::default().with_static_sampler_sites([StaticSamplerSite {
        block: site_block,
        inst: site_inst,
        index: 0,
        count: 1,
    }]);
    let mod_wf = emit_compute_root_with(
        &wf_prog,
        &thread_id_io(&wf_prog),
        &wf_root,
        &wf_bindings,
        [32, 1, 1],
        0,
        options,
    )
    .expect("waterfall gather4_lz with StaticSamplerSite translates");
    dump_module("masked_gather4_lz_waterfall_static_site", &mod_wf.words);

    let mut mem_wf = BTreeMap::new();
    let mut heap_map = HashMap::new();
    let mut wf_images = WaveImages::default();
    wf_images.sampled_2d.insert(0, sentinel());
    for i in 0..4u64 {
        let slot = 10 + i as u32;
        put(&mut heap_map, HEAP + 32 * i, &t_record(slot, 4, 4));
        wf_images.sampled_2d.insert(slot, image(slot));
    }
    put(&mut heap_map, SAMPLERS, &[5, 0, 0, 0]);
    for (k, v) in heap_map {
        mem_wf.insert(k, v);
    }
    let wf_push = vec![
        HEAP as u32,
        (HEAP >> 32) as u32,
        (RECORDS * 32) as u32,
        0,
        OUT as u32,
        (OUT >> 32) as u32,
        512,
        0,
        SAMPLERS as u32,
        (SAMPLERS >> 32) as u32,
    ];
    eval_spirv_wave_images(&mod_wf.words, &wf_push, 32, &mut mem_wf, &mut wf_images);
    for lane in 0..32u64 {
        let idx = lane & 7;
        let slot = if idx < 4 { 10 + idx as u32 } else { 0 };
        let want = if slot == 0 {
            [0; 4]
        } else {
            let (w, h, tx) = &wf_images.sampled_2d[&slot];
            model_gather_2d(*w, *h, tx, 0.375, 0.375, 0, 0, 1)
        };
        assert_eq!(
            read_out_texel(&mem_wf, lane as usize),
            want,
            "waterfall static site lane {lane}"
        );
    }
    assert!(
        wf_images.samples.iter().all(|&(_, _, smp, _, _)| smp == 5),
        "all waterfall samples used static slot 5: {:?}",
        wf_images.samples
    );

    // Without StaticSamplerSite, the lane-varying sampler SGPR is still refused.
    assert!(matches!(
        emit_compute_root(
            &wf_prog,
            &thread_id_io(&wf_prog),
            &wf_root,
            &wf_bindings,
            [32, 1, 1],
            0,
        ),
        Err(ShaderError::Unsupported {
            what: "masked image sample",
            ..
        })
    ));

    // A lane-varying `rsrc` is STILL refused even when `sampler` is overridden by StaticSamplerSite!
    let bad_rsrc = [
        vop1(0x01, 2, 128), // v_mov_b32 v2, 0
        vop1(0x01, 3, 128), // v_mov_b32 v3, 0
        0x7D88_0088,        // v_cmp_gt_u32 vcc, 8, v0
        0xBE88_246A,        // s_and_saveexec_b64 s[8:9], vcc
        mimg_word0_op(IMAGE_GATHER4_LZ, 1, 0x1),
        mimg_word1(4, 2, 8, Some(16)),
        S_ENDPGM,
    ];
    let bad_prog = build(&bad_rsrc, false);
    let bad_root = RootBlock::layout(&[RootShape::Constants(1)], true).expect("bad root");
    let bad_opts = EmitOptions::default().with_static_sampler_sites([StaticSamplerSite {
        block: 0,
        inst: 4,
        index: 0,
        count: 1,
    }]);
    assert!(matches!(
        emit_compute_root_with(
            &bad_prog,
            &thread_id_io(&bad_prog),
            &bad_root,
            &[],
            [32, 1, 1],
            0,
            bad_opts,
        ),
        Err(ShaderError::Unsupported {
            what: "masked image sample",
            ..
        })
    ));
}

#[test]
fn masked_non_fragment_image_sample_variants_across_compute_vertex_mesh_and_waterfall() {
    const IMAGE_SAMPLE: u32 = 0x020;
    const IMAGE_SAMPLE_C: u32 = 0x028;
    const IMAGE_SAMPLE_O: u32 = 0x030;
    const IMAGE_SAMPLE_C_O: u32 = 0x038;

    let texels = sample_texels_4x4();
    let (root, bindings) = root_constants_24();
    let push = stage_push_24(1, 2, 0);

    // 1. Direct narrowed-EXEC Compute, Vertex, and Mesh `image_sample` / `_c` / `_o` / `_c_o`.
    let stages = [
        (TestStage::Compute, "compute", 32usize),
        (TestStage::Vertex, "vertex", 32),
        (TestStage::Mesh, "mesh", 32),
    ];
    for (stage, stage_tag, lanes) in stages {
        for (op, op_tag, has_off, has_cmp) in [
            (IMAGE_SAMPLE, "sample", false, false),
            (IMAGE_SAMPLE_C, "sample_c", false, true),
            (IMAGE_SAMPLE_O, "sample_o", true, false),
            (IMAGE_SAMPLE_C_O, "sample_c_o", true, true),
        ] {
            let mut w = Vec::new();
            match stage {
                TestStage::Compute | TestStage::Vertex => {}
                TestStage::Mesh => {
                    w.push(sop1(3, M0, 22)); // s_mov_b32 m0, s22
                    w.push(0xBF90_0009); // s_sendmsg GS_ALLOC_REQ
                    w.extend([0xD765_0000, 128 << 9 | 193]); // v_mbcnt_lo_u32_b32 v0, -1, 0
                }
                TestStage::Fragment => unreachable!(),
            }
            // v3 = (lane & 3) * 0.25 + 0.125, v4 = 0.25
            w.push(vop2(0x1B, 5, 128 + 3, 0)); // v_and_b32 v5, 3, v0
            w.push(vop1(0x06, 3, 256 + 5)); // v_cvt_f32_u32 v3, v5
            w.extend(vop2_lit(0x08, 3, 3, 0.25f32.to_bits())); // v_mul_f32 v3, 0.25, v3
            w.extend(vop2_lit(0x03, 3, 3, 0.125f32.to_bits())); // v_add_f32 v3, 0.125, v3
            mov_lit(&mut w, 4, 0.25f32.to_bits());
            let mut vaddr = 3u32;
            if has_cmp {
                vaddr -= 1;
                mov_lit(&mut w, vaddr, 0.55f32.to_bits());
            }
            if has_off {
                vaddr -= 1;
                mov_lit(&mut w, vaddr, pack_offset(1, 1));
            }
            fill_old_vgprs(&mut w, 6);
            w.push(S_MOV_B64_S2_EXEC);
            w.push(0x7DA8_0084); // v_cmpx_gt_u32 exec, 4, v0 (lanes 0..3 active)
            let dmask = if has_cmp { 0x1 } else { 0xF };
            w.extend([
                mimg_word0_op(op, 1, dmask),
                mimg_word1(6, vaddr as u8, 8, Some(16)),
            ]);
            w.push(S_MOV_B64_EXEC_S2);
            store_v4_global(&mut w, 0, 5, 6, 20);
            if matches!(stage, TestStage::Mesh) {
                mov_lit(&mut w, 10, 0.0f32.to_bits());
                mov_lit(&mut w, 11, 1.0f32.to_bits());
                w.extend([
                    0xF800_00CF,
                    (11 << 24) | (10 << 16) | (10 << 8) | 10,
                    0xF800_0141,
                    0x0000_0000,
                ]);
            }
            w.push(S_ENDPGM);

            let program = build(&w, false);
            let module = match stage {
                TestStage::Compute => emit_compute_root(
                    &program,
                    &thread_id_io(&program),
                    &root,
                    &bindings,
                    [32, 1, 1],
                    0,
                ),
                TestStage::Vertex => {
                    let io = Io {
                        inputs: vec![(input_of(&program, Reg::V(0)), Input::VertexId)],
                        interps: Vec::new(),
                        exports: Vec::new(),
                        initialized_sgprs: None,
                    };
                    emit_vertex_root(&program, &io, &root, &bindings, VertexOptions::default())
                }
                TestStage::Mesh => {
                    let shape = MeshShape {
                        group_size: 32,
                        max_vertices: 4,
                        max_primitives: 1,
                        topology: MeshTopology::Triangles,
                        lds_bytes: 0,
                    };
                    emit_mesh_root(
                        &program,
                        &no_io(),
                        &root,
                        &bindings,
                        shape,
                        MeshOptions::default(),
                    )
                }
                TestStage::Fragment => unreachable!(),
            }
            .unwrap_or_else(|e| panic!("{stage_tag}_{op_tag} failed: {e:?}"));
            dump_module(&format!("masked_stage_{stage_tag}_{op_tag}"), &module.words);

            let mut images = WaveImages::default();
            images.sampled_2d.insert(1, (4, 4, texels.clone()));
            let mut memory = BTreeMap::new();
            match stage {
                TestStage::Compute => {
                    eval_spirv_wave_images(&module.words, &push, lanes, &mut memory, &mut images);
                }
                TestStage::Vertex => {
                    let lane_inputs: Vec<_> = (0..lanes)
                        .map(|l| vec![(11, 42, [l as u32, 0, 0, 0])])
                        .collect();
                    eval_spirv_stage_wave_images(
                        &module.words,
                        &push,
                        &mut memory,
                        &lane_inputs,
                        &mut images,
                    );
                }
                TestStage::Mesh => {
                    let lane_inputs = vec![Vec::new(); lanes];
                    eval_spirv_stage_wave_images(
                        &module.words,
                        &push,
                        &mut memory,
                        &lane_inputs,
                        &mut images,
                    );
                }
                TestStage::Fragment => unreachable!(),
            }
            for lane in 0..lanes {
                let got = read_out_texel(&memory, lane);
                if lane < 4 {
                    let x = (lane as u32 + u32::from(has_off)).clamp(0, 3);
                    let y = (1u32 + u32::from(has_off)).clamp(0, 3);
                    let tx = texels[(y * 4 + x) as usize];
                    if has_cmp {
                        let r = f32::from_bits(tx[0]);
                        let want = if 0.55 < r { 1.0f32 } else { 0.0f32 }.to_bits();
                        assert_eq!(got[0], want, "{stage_tag}_{op_tag} active lane {lane}");
                        assert_eq!(got[1..], old_texel(6)[1..]);
                    } else {
                        assert_eq!(got, tx, "{stage_tag}_{op_tag} active lane {lane}");
                    }
                } else {
                    assert_eq!(
                        got,
                        old_texel(6),
                        "{stage_tag}_{op_tag} inactive lane {lane}"
                    );
                }
            }
        }
    }

    // 2. Waterfall `s_ff1_i32_b64` + `v_readlane_b32` + `image_sample` (compute) over heap T#/S#.
    let mut wf = vec![
        s_mov_const(9, 128),
        s_mov_const(11, 128),
        0x3602_0087, // v_and_b32 v1, 7, v0
        vop2(0x1B, 2, 128 + 3, 0), // v_and_b32 v2, 3, v0
        vop1(0x06, 2, 256 + 2),    // v_cvt_f32_u32 v2, v2
        0x1004_04F0,               // v_mul_f32 v2, 0.5, v2
        vop2(0x16, 3, 128 + 2, 0), // v_lshrrev_b32 v3, 2, v0
        vop1(0x06, 3, 256 + 3),    // v_cvt_f32_u32 v3, v3
        0x1006_06F0,               // v_mul_f32 v3, 0.5, v3
        s_lshl(12, 16, 4),
    ];
    wf.extend(s_load_soffset(2, 32, 10, 12));
    fill_old_vgprs(&mut wf, 4);
    wf.extend([S_MOV_B64_S2_EXEC, S_MOV_B64_S4_EXEC]);
    let top = wf.len();
    wf.push(0xBE86_147E); // s_ff1_i32_b64 s6, exec
    wf.extend([0xD760_0006, 0x0000_0D01]); // v_readlane_b32 s6, v1, s6
    wf.push(V_CMPX_EQ_S6_V1);
    wf.push(s_lshl(7, 6, 5));
    wf.extend(s_load_soffset(3, 24, 8, 7));
    wf.extend([
        mimg_word0_op(IMAGE_SAMPLE, 1, 0xF),
        mimg_word1(4, 2, 24, Some(32)),
    ]);
    wf.push(S_ANDN2_WREXEC_B32_S4_S4);
    let back = (top as i32 - (wf.len() as i32 + 1)) as u16 as u32;
    wf.push(0xBF89_0000 | back);
    wf.push(S_MOV_B64_EXEC_S2);
    store_v4_global(&mut wf, 0, 8, 4, 20);
    wf.push(S_ENDPGM);

    let wf_root = RootBlock::layout(
        &[
            RootShape::Heap(HeapKind::Resource),
            RootShape::Heap(HeapKind::Sampler),
            RootShape::Constants(1),
            RootShape::Descriptor,
        ],
        false,
    )
    .expect("wf root");
    let mut wf_bindings = vec![
        (8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 })),
        (10, SgprBinding::Heap(HeapBinding::Ptr32 { field: 1 })),
        (16, SgprBinding::Constant { field: 2, dword: 0 }),
    ];
    wf_bindings.extend((0..4).map(|d| (20 + d as u8, SgprBinding::Descriptor { field: 3, dword: d })));
    let wf_prog = build(&wf, false);
    let wf_mod = emit_compute_root(
        &wf_prog,
        &thread_id_io(&wf_prog),
        &wf_root,
        &wf_bindings,
        [32, 1, 1],
        0,
    )
    .expect("ff1+readlane image_sample waterfall");
    dump_module("masked_ff1_readlane_image_sample_waterfall", &wf_mod.words);
    let mut init_mem = HashMap::new();
    for i in 0..RECORDS {
        put(&mut init_mem, HEAP + 32 * i, &t_record(10 + i as u32, 4, 4));
    }
    put(&mut init_mem, SAMPLERS, &[1, 0, 0, 0]);
    let mut memory: BTreeMap<u64, u32> = init_mem.into_iter().collect();
    let mut images = WaveImages::default();
    images.sampled_2d.insert(0, sentinel());
    for i in 0..RECORDS {
        images.sampled_2d.insert(10 + i as u32, image(10 + i as u32));
    }
    let wf_push = vec![
        HEAP as u32,
        (HEAP >> 32) as u32,
        (32 * RECORDS) as u32,
        0,
        SAMPLERS as u32,
        (SAMPLERS >> 32) as u32,
        16,
        0,
        0,
        OUT as u32,
        (OUT >> 32) as u32,
        4096,
        0,
    ];
    eval_spirv_wave_images(&wf_mod.words, &wf_push, 32, &mut memory, &mut images);
    for lane in 0..32usize {
        let index = u64::from(lane as u32 & 7);
        let (u, v) = ((lane as u32 & 3) as f32 * 0.5, (lane as u32 >> 2) as f32 * 0.5);
        let x = ((u * 4.0).floor() as i32).clamp(0, 3) as u32;
        let y = ((v * 4.0).floor() as i32).clamp(0, 3) as u32;
        let want = if index < RECORDS {
            image(10 + index as u32).2[(y * 4 + x) as usize]
        } else {
            [0; 4]
        };
        assert_eq!(read_out_texel(&memory, lane), want, "wf lane {lane}");
    }
}
