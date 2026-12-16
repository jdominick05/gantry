//! Issue #455: opt-in `PositionOutputs` & Vertex `exp pos1..pos3` lowering.
//!
//! Covers:
//! - Default `None` preservation of `"vertex export target"` and byte-for-byte
//!   zero-diff on existing Vertex/Fragment modules;
//! - `PA_CL_VS_OUT_CNTL` decoding, slot compaction, dense `ClipDistance[0..M]`
//!   / `CullDistance[0..N]` remapping (`M + N <= 8`), and side-bus packing;
//! - Upfront validation & named `"vertex output semantic"` / `"vertex export target"`
//!   / `"compressed export"` refusals;
//! - Capabilities (`ClipDistance`, `CullDistance`, `ShaderLayer`, `ShaderViewportIndex`),
//!   single `OpTypeArray %f32 %len` dedup, partial & multi-export `EN` handling,
//!   unwritten lower-slot entry zero-init, and `flip_y` isolation on `pos0`;
//! - Word-for-word mirrors of all hand-encoded shaders in `gfxstage/posoutputs.rs`.

use super::*;
use crate::io::{Input, Io};
use crate::spirv::{
    MeshOptions, MeshShape, MeshTopology, ParamWidths, PosChannel, PosSemantic, PositionOutputs,
    RootBlock, RootShape, SgprBinding, VertexOptions, emit_fragment_root, emit_fragment_root_with,
    emit_mesh_root, emit_mesh_root_with, emit_vertex_root_with,
};

const S_ENDPGM: u32 = 0xBF81_0000;

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

const fn vintrp(op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32) -> u32 {
    0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
}

const fn exp_inst(
    target: u32,
    en: u32,
    v: [u32; 4],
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
    [w0, (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0]]
}

fn build_attr_vertex(exports: &[[u32; 2]], attr_count: u8) -> (Program, Io) {
    let mut words = Vec::new();
    for e in exports {
        words.extend_from_slice(e);
    }
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let inputs = (0..attr_count)
        .filter_map(|r| {
            let (_, val) = program.inputs.iter().find(|(reg, _)| *reg == Reg::V(r))?;
            Some((
                *val,
                Input::Attribute {
                    row: r / 4,
                    channel: r % 4,
                },
            ))
        })
        .collect();
    let io = Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    (program, io)
}

fn emit_vs(
    exports: &[[u32; 2]],
    attr_count: u8,
    options: VertexOptions,
    widths: &ParamWidths,
) -> Result<SpirvModule, ShaderError> {
    let (program, io) = build_attr_vertex(exports, attr_count);
    let root = RootBlock::layout(&[], false).expect("empty root");
    emit_vertex_root_with(&program, &io, &root, &[], options, widths)
}

fn eval_vs(
    module: &SpirvModule,
    attr0: [u32; 4],
    attr1: [u32; 4],
) -> std::collections::HashMap<(u32, u32), Vec<u32>> {
    let mut memory = std::collections::BTreeMap::new();
    eval_spirv_stage(
        &module.words,
        &[],
        &mut memory,
        &[(30, 0, attr0), (30, 1, attr1)],
    )
}

fn capabilities(words: &[u32]) -> Vec<u32> {
    instructions(words)
        .into_iter()
        .filter_map(|(op, ops)| (op == OP_CAPABILITY).then(|| ops[0]))
        .collect()
}

fn refusal_what(result: Result<SpirvModule, ShaderError>) -> &'static str {
    match result {
        Err(ShaderError::Unsupported { what, .. }) => what,
        other => panic!(
            "expected Unsupported, got {:?}",
            other.map(|m| m.words.len())
        ),
    }
}

#[test]
fn default_none_preserves_refusals_and_is_zero_diff() {
    let pos0 = exp_inst(12, 0xF, [0, 1, 2, 3], false, true, false);
    let pos1 = exp_inst(13, 0x1, [4, 0, 0, 0], false, false, false);

    assert_eq!(
        refusal_what(emit_vs(
            &[pos0, pos1],
            5,
            VertexOptions::default(),
            &ParamWidths::default(),
        )),
        "vertex export target"
    );

    let base = emit_vs(
        &[pos0],
        4,
        VertexOptions::default(),
        &ParamWidths::default(),
    )
    .expect("base vertex");
    let with_empty = emit_vs(
        &[pos0],
        4,
        VertexOptions::default(),
        &ParamWidths::default().with_position_outputs(PositionOutputs::new()),
    )
    .expect("vertex with empty PositionOutputs");
    assert_eq!(base.words, with_empty.words);

    // Fragment stage ignores PositionOutputs cleanly with zero diff.
    let fs_words = [
        vintrp(2, 0, 0, 0, 2),
        exp_inst(0, 0xF, [0, 0, 0, 0], false, true, true)[0],
        exp_inst(0, 0xF, [0, 0, 0, 0], false, true, true)[1],
        S_ENDPGM,
    ];
    let fs_prog = build(&fs_words, false);
    let fs_io = Io::default();
    let root = RootBlock::layout(&[], false).expect("empty root");
    let fs_base = emit_fragment_root(&fs_prog, &fs_io, &root, &[]).expect("fs base");
    let fs_with = emit_fragment_root_with(
        &fs_prog,
        &fs_io,
        &root,
        &[],
        &ParamWidths::default().with_position_outputs(PositionOutputs::from_pa_cl_vs_out_cntl(
            (1 << 24) | (1 << 21) | (1 << 19) | (1 << 18) | (1 << 16),
        )),
    )
    .expect("fs with pos outputs");
    assert_eq!(fs_base.words, fs_with.words);
}

#[test]
fn pa_cl_vs_out_cntl_and_manual_builder_refusals() {
    let pos0 = exp_inst(12, 0xF, [0, 1, 2, 3], false, true, false);
    let pos1 = exp_inst(13, 0xF, [4, 5, 6, 7], false, false, false);
    let pos2 = exp_inst(14, 0xF, [4, 5, 6, 7], false, false, false);
    let pos1_compr = exp_inst(13, 0xF, [4, 5, 0, 0], true, false, false);

    // Unsupported hardware bits: 17 (EdgeFlag), 20 (KillFlag), 25..=31.
    for bit in [17u32, 20, 25, 26, 27, 28, 29, 30, 31] {
        let widths = ParamWidths::default()
            .with_position_outputs(PositionOutputs::from_pa_cl_vs_out_cntl(1 << bit));
        // Even with no exp pos1..pos3, upfront validation refuses invalid metadata.
        assert_eq!(
            refusal_what(emit_vs(&[pos0], 4, VertexOptions::default(), &widths)),
            "vertex output semantic",
            "bit {bit} should refuse"
        );
    }

    // Inconsistent vector enables.
    for raw in [
        1 << 16,          // PointSize without MISC_VEC_ENA
        1 << 18,          // Layer without MISC_VEC_ENA
        1 << 19,          // ViewportIndex without MISC_VEC_ENA
        1 << 0,           // CLIP0 without CCDIST0_ENA
        1 << 8,           // CULL0 without CCDIST0_ENA
        1 << 4,           // CLIP4 without CCDIST1_ENA
        1 << 12,          // CULL4 without CCDIST1_ENA
        (1 << 22) | 0x10, // CLIP4 with only CCDIST0_ENA
    ] {
        let widths = ParamWidths::default()
            .with_position_outputs(PositionOutputs::from_pa_cl_vs_out_cntl(raw));
        assert_eq!(
            refusal_what(emit_vs(&[pos0, pos1], 8, VertexOptions::default(), &widths)),
            "vertex output semantic",
            "inconsistent raw={raw:#x}"
        );
    }

    // M + N > 8 from PA_CL_VS_OUT_CNTL.
    let over_combined = (1 << 22) | (1 << 23) | 0x1F | (0x0F << 8);
    assert_eq!(
        refusal_what(emit_vs(
            &[pos0],
            4,
            VertexOptions::default(),
            &ParamWidths::default()
                .with_position_outputs(PositionOutputs::from_pa_cl_vs_out_cntl(over_combined)),
        )),
        "vertex output semantic"
    );

    // Unallocated slot refuses "vertex export target"; compressed pos1 refuses "compressed export".
    let only_pos1 = ParamWidths::default().with_position_outputs(
        PositionOutputs::from_pa_cl_vs_out_cntl((1 << 21) | (1 << 16)),
    );
    assert_eq!(
        refusal_what(emit_vs(
            &[pos0, pos2],
            8,
            VertexOptions::default(),
            &only_pos1
        )),
        "vertex export target"
    );
    assert_eq!(
        refusal_what(emit_vs(
            &[pos0, pos1_compr],
            6,
            VertexOptions::default(),
            &only_pos1
        )),
        "compressed export"
    );

    // Manual PositionOutputs builder validation errors.
    let bad_layouts = [
        PositionOutputs::new().with_slot(0, [PosChannel::Unused; 4]),
        PositionOutputs::new().with_slot(4, [PosChannel::Unused; 4]),
        PositionOutputs::new().with_slot(
            1,
            [
                PosChannel::Scalar(PosSemantic::Unsupported),
                PosChannel::Unused,
                PosChannel::Unused,
                PosChannel::Unused,
            ],
        ),
        PositionOutputs::new().with_slot(
            1,
            [
                PosChannel::Scalar(PosSemantic::PointSize),
                PosChannel::Scalar(PosSemantic::PointSize),
                PosChannel::Unused,
                PosChannel::Unused,
            ],
        ),
        PositionOutputs::new().with_slot(
            1,
            [
                PosChannel::Scalar(PosSemantic::Layer),
                PosChannel::PackedLayerViewport {
                    layer: true,
                    viewport: false,
                },
                PosChannel::Unused,
                PosChannel::Unused,
            ],
        ),
        PositionOutputs::new().with_slot(
            1,
            [
                PosChannel::Scalar(PosSemantic::ViewportIndex),
                PosChannel::PackedLayerViewport {
                    layer: false,
                    viewport: true,
                },
                PosChannel::Unused,
                PosChannel::Unused,
            ],
        ),
        PositionOutputs::new().with_slot(
            1,
            [
                PosChannel::Scalar(PosSemantic::ClipDistance(1)),
                PosChannel::Unused,
                PosChannel::Unused,
                PosChannel::Unused,
            ],
        ),
        PositionOutputs::new().with_slot(
            1,
            [
                PosChannel::Scalar(PosSemantic::ClipDistance(0)),
                PosChannel::Scalar(PosSemantic::ClipDistance(2)),
                PosChannel::Unused,
                PosChannel::Unused,
            ],
        ),
        PositionOutputs::new().with_slot(
            1,
            [
                PosChannel::Scalar(PosSemantic::CullDistance(0)),
                PosChannel::Scalar(PosSemantic::CullDistance(0)),
                PosChannel::Unused,
                PosChannel::Unused,
            ],
        ),
        PositionOutputs::new().with_slot(
            1,
            [
                PosChannel::Scalar(PosSemantic::ClipDistance(8)),
                PosChannel::Unused,
                PosChannel::Unused,
                PosChannel::Unused,
            ],
        ),
        PositionOutputs::new()
            .with_slot(
                1,
                [
                    PosChannel::ClipAndCull { clip: 0, cull: 0 },
                    PosChannel::Scalar(PosSemantic::ClipDistance(1)),
                    PosChannel::Scalar(PosSemantic::ClipDistance(2)),
                    PosChannel::Scalar(PosSemantic::ClipDistance(3)),
                ],
            )
            .with_slot(
                2,
                [
                    PosChannel::Scalar(PosSemantic::ClipDistance(4)),
                    PosChannel::Scalar(PosSemantic::CullDistance(1)),
                    PosChannel::Scalar(PosSemantic::CullDistance(2)),
                    PosChannel::Scalar(PosSemantic::CullDistance(3)),
                ],
            )
            .with_slot(
                3,
                [
                    PosChannel::Scalar(PosSemantic::CullDistance(4)),
                    PosChannel::Unused,
                    PosChannel::Unused,
                    PosChannel::Unused,
                ],
            ),
    ];
    for (idx, layout) in bad_layouts.into_iter().enumerate() {
        let widths = ParamWidths::default().with_position_outputs(layout);
        assert_eq!(
            refusal_what(emit_vs(&[pos0], 4, VertexOptions::default(), &widths)),
            "vertex output semantic",
            "bad_layout[{idx}]"
        );
    }
}

#[test]
fn point_size_and_compacted_clip_cull_execute_and_dedup_arrays() {
    let pos0 = exp_inst(12, 0xF, [0, 1, 2, 3], false, true, false);
    let pos1 = exp_inst(13, 0xF, [4, 5, 6, 7], false, false, false);
    let pos2 = exp_inst(14, 0xF, [4, 5, 6, 7], false, false, false);
    let pos3 = exp_inst(15, 0xF, [0, 1, 2, 3], false, false, false);

    // 1. PointSize only on pos1.x (no extra capabilities).
    let ps_widths = ParamWidths::default().with_position_outputs(
        PositionOutputs::from_pa_cl_vs_out_cntl((1 << 21) | (1 << 16)),
    );
    let ps_mod = emit_vs(
        &[pos0, exp_inst(13, 0x1, [4, 0, 0, 0], false, false, false)],
        5,
        VertexOptions::default(),
        &ps_widths,
    )
    .expect("point size");
    dump_module("vs_pos_point_size", &ps_mod.words);
    let ps_caps = capabilities(&ps_mod.words);
    assert!(!ps_caps.contains(&32));
    assert!(!ps_caps.contains(&33));
    assert!(!ps_caps.contains(&69));
    assert!(!ps_caps.contains(&70));
    let outs = eval_vs(
        &ps_mod,
        [0, 0, 0, 1.0f32.to_bits()],
        [4.5f32.to_bits(), 0, 0, 0],
    );
    assert_eq!(outs[&(11, 1)], vec![4.5f32.to_bits()]);

    // 2. Compacted ClipDistance[0..4] on pos1 (MISC=0, CCDIST0=1).
    let clip_widths = ParamWidths::default()
        .with_position_outputs(PositionOutputs::from_pa_cl_vs_out_cntl((1 << 22) | 0x0F));
    let clip_mod =
        emit_vs(&[pos0, pos1], 8, VertexOptions::default(), &clip_widths).expect("compacted clip4");
    dump_module("vs_pos_clip4_compacted", &clip_mod.words);
    let clip_caps = capabilities(&clip_mod.words);
    assert!(clip_caps.contains(&32));
    assert!(!clip_caps.contains(&33));
    let cvals = [
        (-0.5f32).to_bits(),
        0.25f32.to_bits(),
        1.5f32.to_bits(),
        (-2.0f32).to_bits(),
    ];
    let outs = eval_vs(&clip_mod, [0, 0, 0, 1.0f32.to_bits()], cvals);
    assert_eq!(outs[&(11, 3)], cvals.to_vec());

    // 3. PointSize (pos1) + ClipDistance[0..4] (pos2) + CullDistance[0..4] (pos3):
    // single OpTypeArray %f32 %4 deduplication.
    let full_raw = (1 << 21) | (1 << 16) | (1 << 22) | 0x0F | (1 << 23) | (0xF0 << 8);
    let full_widths = ParamWidths::default()
        .with_position_outputs(PositionOutputs::from_pa_cl_vs_out_cntl(full_raw));
    let full_mod = emit_vs(
        &[
            pos0,
            exp_inst(13, 0x1, [4, 0, 0, 0], false, false, false),
            pos2,
            pos3,
        ],
        8,
        VertexOptions::default(),
        &full_widths,
    )
    .expect("clip4 + cull4 + psize");
    dump_module("vs_pos_clip4_cull4_psize", &full_mod.words);
    let full_caps = capabilities(&full_mod.words);
    assert!(full_caps.contains(&32));
    assert!(full_caps.contains(&33));
    let insts = instructions(&full_mod.words);
    let f32_ty = type_32(&insts, 22);
    let f32_arrays = insts
        .iter()
        .filter(|(op, ops)| *op == OP_TYPE_ARRAY && ops[1] == f32_ty)
        .count();
    assert_eq!(
        f32_arrays, 1,
        "ClipDistance[4] and CullDistance[4] must share one OpTypeArray"
    );

    let a0 = [
        0.1f32.to_bits(),
        0.2f32.to_bits(),
        0.3f32.to_bits(),
        0.4f32.to_bits(),
    ];
    let a1 = [
        6.0f32.to_bits(),
        (-1.25f32).to_bits(),
        2.5f32.to_bits(),
        3.75f32.to_bits(),
    ];
    let outs = eval_vs(&full_mod, a0, a1);
    assert_eq!(outs[&(11, 1)], vec![a1[0]]);
    assert_eq!(outs[&(11, 3)], a1.to_vec());
    assert_eq!(outs[&(11, 4)], a0.to_vec());

    // 4. Interleaved + dual ClipAndCull: CLIP=0b0101, CULL=0b1011.
    let dual_raw = (1 << 22) | 0b0101 | (0b1011 << 8);
    let dual_widths = ParamWidths::default()
        .with_position_outputs(PositionOutputs::from_pa_cl_vs_out_cntl(dual_raw));
    let dual_mod = emit_vs(&[pos0, pos1], 8, VertexOptions::default(), &dual_widths)
        .expect("interleaved clip and cull");
    dump_module("vs_pos_clip_and_cull_dual", &dual_mod.words);
    let outs = eval_vs(&dual_mod, [0; 4], a1);
    assert_eq!(outs[&(11, 3)], vec![a1[0], a1[2]]);
    assert_eq!(outs[&(11, 4)], vec![a1[0], a1[1], a1[3]]);
}

#[test]
fn layer_and_viewport_discrete_and_side_bus_execute() {
    let pos0 = exp_inst(12, 0xF, [0, 1, 2, 3], false, true, false);

    // Discrete Layer (pos1.z) + ViewportIndex (pos1.w).
    let disc_raw = (1 << 21) | (1 << 18) | (1 << 19);
    let disc_widths = ParamWidths::default()
        .with_position_outputs(PositionOutputs::from_pa_cl_vs_out_cntl(disc_raw));
    let disc_mod = emit_vs(
        &[pos0, exp_inst(13, 0xC, [0, 0, 4, 5], false, false, false)],
        6,
        VertexOptions::default(),
        &disc_widths,
    )
    .expect("discrete layer and viewport");
    dump_module("vs_pos_layer_vp_discrete", &disc_mod.words);
    let caps = capabilities(&disc_mod.words);
    assert!(caps.contains(&69));
    assert!(caps.contains(&70));
    assert!(!caps.contains(&57));
    assert!(!caps.contains(&5254));
    let outs = eval_vs(&disc_mod, [0; 4], [7, 2, 0, 0]);
    assert_eq!(outs[&(11, 9)], vec![7]);
    assert_eq!(outs[&(11, 10)], vec![2]);

    // RDNA 2 side-bus packed pos1.z = (vp << 16) | layer, masking upper/reserved noise.
    let sb_raw = (1 << 24) | (1 << 21) | (1 << 18) | (1 << 19);
    let sb_widths = ParamWidths::default()
        .with_position_outputs(PositionOutputs::from_pa_cl_vs_out_cntl(sb_raw));
    let sb_mod = emit_vs(
        &[pos0, exp_inst(13, 0x4, [0, 0, 4, 0], false, false, false)],
        5,
        VertexOptions::default(),
        &sb_widths,
    )
    .expect("side-bus layer and viewport");
    dump_module("vs_pos_layer_vp_sidebus", &sb_mod.words);
    let packed = (0xF << 20) | (3 << 16) | (0x1F << 11) | 5;
    let outs = eval_vs(&sb_mod, [0; 4], [packed, 0, 0, 0]);
    assert_eq!(outs[&(11, 9)], vec![5]);
    assert_eq!(outs[&(11, 10)], vec![3]);

    // Layer-only side-bus emits ShaderLayer (69) without ShaderViewportIndex (70).
    let layer_only = ParamWidths::default().with_position_outputs(
        PositionOutputs::from_pa_cl_vs_out_cntl((1 << 24) | (1 << 21) | (1 << 18)),
    );
    let lo_mod = emit_vs(
        &[pos0, exp_inst(13, 0x4, [0, 0, 4, 0], false, false, false)],
        5,
        VertexOptions::default(),
        &layer_only,
    )
    .expect("layer only");
    let lo_caps = capabilities(&lo_mod.words);
    assert!(lo_caps.contains(&69));
    assert!(!lo_caps.contains(&70));
}

#[test]
fn partial_en_multi_export_unused_slots_and_flip_y_isolation() {
    let pos0 = exp_inst(12, 0xF, [0, 1, 2, 3], false, true, false);

    // 1. Single partial export zero-fills disabled elements and flip_y affects pos0.y only.
    let clip4 = ParamWidths::default()
        .with_position_outputs(PositionOutputs::from_pa_cl_vs_out_cntl((1 << 22) | 0x0F));
    let single_partial = emit_vs(
        &[pos0, exp_inst(13, 0x3, [4, 5, 0, 0], false, false, false)],
        6,
        VertexOptions { flip_y: true },
        &clip4,
    )
    .expect("single partial clip4");
    dump_module("vs_pos_single_partial_flip_y", &single_partial.words);
    let outs = eval_vs(
        &single_partial,
        [1.0f32.to_bits(), 2.0f32.to_bits(), 0, 1.0f32.to_bits()],
        [3.0f32.to_bits(), 4.0f32.to_bits(), 0, 0],
    );
    assert_eq!(outs[&(11, 0)][1], (-2.0f32).to_bits());
    assert_eq!(
        outs[&(11, 3)],
        vec![3.0f32.to_bits(), 4.0f32.to_bits(), 0, 0]
    );

    // 2. Multi-export partial pos1 composes without clobbering earlier channels.
    let multi_partial = emit_vs(
        &[
            pos0,
            exp_inst(13, 0x3, [4, 5, 0, 0], false, false, false),
            exp_inst(13, 0xC, [0, 0, 6, 7], false, false, false),
        ],
        8,
        VertexOptions::default(),
        &clip4,
    )
    .expect("multi partial clip4");
    dump_module("vs_pos_multi_partial", &multi_partial.words);
    let outs = eval_vs(
        &multi_partial,
        [0; 4],
        [
            1.0f32.to_bits(),
            2.0f32.to_bits(),
            3.0f32.to_bits(),
            4.0f32.to_bits(),
        ],
    );
    assert_eq!(
        outs[&(11, 3)],
        vec![
            1.0f32.to_bits(),
            2.0f32.to_bits(),
            3.0f32.to_bits(),
            4.0f32.to_bits()
        ]
    );

    // 3. Unused lower slot + active upper slot: ClipDistance[0..4] in pos2 (unused),
    // ClipDistance[4..6] in pos3 (exported) -> len 6 with indices 0..4 entry zero-init.
    let split_clip_raw = (1 << 21) | (1 << 16) | (1 << 22) | 0x0F | (1 << 23) | 0x30;
    let split_clip = ParamWidths::default()
        .with_position_outputs(PositionOutputs::from_pa_cl_vs_out_cntl(split_clip_raw));
    let upper_only = emit_vs(
        &[pos0, exp_inst(15, 0x3, [4, 5, 0, 0], false, false, false)],
        6,
        VertexOptions::default(),
        &split_clip,
    )
    .expect("upper clip slot only");
    dump_module("vs_pos_upper_clip_only", &upper_only.words);
    let caps = capabilities(&upper_only.words);
    assert!(caps.contains(&32));
    let outs = eval_vs(
        &upper_only,
        [0; 4],
        [5.0f32.to_bits(), 6.0f32.to_bits(), 0, 0],
    );
    assert_eq!(
        outs[&(11, 3)],
        vec![0, 0, 0, 0, 5.0f32.to_bits(), 6.0f32.to_bits()]
    );

    // 4. Unused upper slot: pos1 PointSize exported, pos2 ClipDistance unused -> no ClipDistance cap.
    let lower_only = emit_vs(
        &[pos0, exp_inst(13, 0x1, [4, 0, 0, 0], false, false, false)],
        5,
        VertexOptions::default(),
        &split_clip,
    )
    .expect("lower psize slot only");
    let lower_caps = capabilities(&lower_only.words);
    assert!(!lower_caps.contains(&32));
    assert!(!lower_caps.contains(&33));
}

#[test]
fn gfxstage_pos_outputs_demo_shaders_match_interpreter() {
    // Mirror 1: clip_cull_vertex_words from gfxstage/posoutputs.rs
    let mut clip_cull_vs = vec![vop1(0x01, 3, 128), vop1(0x01, 4, 242)];
    clip_cull_vs.extend_from_slice(&exp_inst(12, 0xF, [0, 1, 3, 4], false, true, false));
    clip_cull_vs.extend_from_slice(&exp_inst(13, 0x3, [0, 2, 0, 0], false, false, false));
    clip_cull_vs.push(S_ENDPGM);
    let vs1_prog = build(&clip_cull_vs, false);
    let vs1_io = Io {
        inputs: (0..3u8)
            .map(|c| {
                let (_, v) = vs1_prog
                    .inputs
                    .iter()
                    .find(|(r, _)| *r == Reg::V(c))
                    .unwrap();
                (*v, Input::Attribute { row: 0, channel: c })
            })
            .collect(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let empty_root = RootBlock::layout(&[], false).unwrap();
    let const4_root = RootBlock::layout(&[RootShape::Constants(4)], false).unwrap();
    let vs1_widths = ParamWidths::default()
        .with_position_outputs(PositionOutputs::from_pa_cl_vs_out_cntl(0x0040_0201));
    let vs1_mod = emit_vertex_root_with(
        &vs1_prog,
        &vs1_io,
        &const4_root,
        &[],
        VertexOptions::default(),
        &vs1_widths,
    )
    .expect("clip_cull_vs");
    dump_module("vs_pos_demo_clip_cull", &vs1_mod.words);
    let outs = eval_vs(
        &vs1_mod,
        [
            (-0.25f32).to_bits(),
            0.5f32.to_bits(),
            (-1.0f32).to_bits(),
            0,
        ],
        [0; 4],
    );
    assert_eq!(outs[&(11, 3)], vec![(-0.25f32).to_bits()]);
    assert_eq!(outs[&(11, 4)], vec![(-1.0f32).to_bits()]);

    // Mirror 2: point_size_vertex_words from gfxstage/posoutputs.rs
    let mut psize_vs = vec![vop1(0x01, 3, 128), vop1(0x01, 4, 242)];
    psize_vs.extend_from_slice(&exp_inst(12, 0xF, [0, 1, 3, 4], false, true, false));
    psize_vs.extend_from_slice(&exp_inst(13, 0x1, [2, 0, 0, 0], false, false, false));
    psize_vs.push(S_ENDPGM);
    let vs2_prog = build(&psize_vs, false);
    let vs2_io = Io {
        inputs: (0..3u8)
            .map(|c| {
                let (_, v) = vs2_prog
                    .inputs
                    .iter()
                    .find(|(r, _)| *r == Reg::V(c))
                    .unwrap();
                (*v, Input::Attribute { row: 0, channel: c })
            })
            .collect(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let vs2_widths = ParamWidths::default()
        .with_position_outputs(PositionOutputs::from_pa_cl_vs_out_cntl(0x0021_0000));
    let vs2_mod = emit_vertex_root_with(
        &vs2_prog,
        &vs2_io,
        &const4_root,
        &[],
        VertexOptions::default(),
        &vs2_widths,
    )
    .expect("psize_vs");
    dump_module("vs_pos_demo_point_size", &vs2_mod.words);
    let outs = eval_vs(&vs2_mod, [0, 0, 4.0f32.to_bits(), 0], [0; 4]);
    assert_eq!(outs[&(11, 1)], vec![4.0f32.to_bits()]);

    // Mirror 3: layer_viewport_vertex_words from gfxstage/posoutputs.rs
    let mut lv_vs = vec![vop1(0x01, 6, 128), vop1(0x01, 7, 242)];
    lv_vs.extend_from_slice(&exp_inst(12, 0xF, [0, 1, 6, 7], false, true, false));
    lv_vs.extend_from_slice(&exp_inst(13, 0x4, [0, 0, 2, 0], false, false, false));
    lv_vs.extend_from_slice(&exp_inst(32, 0xF, [3, 4, 5, 7], false, false, false));
    lv_vs.push(S_ENDPGM);
    let vs3_prog = build(&lv_vs, false);
    let vs3_inputs = [
        (0u8, 0u8, 0u8),
        (1, 0, 1),
        (2, 1, 0),
        (3, 2, 0),
        (4, 2, 1),
        (5, 2, 2),
    ]
    .into_iter()
    .map(|(r, row, channel)| {
        let (_, v) = vs3_prog
            .inputs
            .iter()
            .find(|(reg, _)| *reg == Reg::V(r))
            .unwrap();
        (*v, Input::Attribute { row, channel })
    })
    .collect();
    let vs3_io = Io {
        inputs: vs3_inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let vs3_widths = ParamWidths::default()
        .with_position_outputs(PositionOutputs::from_pa_cl_vs_out_cntl(0x012C_0000));
    let vs3_mod = emit_vertex_root_with(
        &vs3_prog,
        &vs3_io,
        &empty_root,
        &[],
        VertexOptions::default(),
        &vs3_widths,
    )
    .expect("layer_viewport_vs");
    dump_module("vs_pos_demo_layer_vp", &vs3_mod.words);
    let mut mem = std::collections::BTreeMap::new();
    let packed = (0xA0 << 20) | (1 << 16) | (1 << 11) | 1;
    let outs = eval_spirv_stage(
        &vs3_mod.words,
        &[],
        &mut mem,
        &[
            (30, 0, [0, 0, 0, 0]),
            (30, 1, [packed, 0, 0, 0]),
            (30, 2, [0, 1.0f32.to_bits(), 0, 0]),
        ],
    );
    assert_eq!(outs[&(11, 9)], vec![1]);
    assert_eq!(outs[&(11, 10)], vec![1]);

    // Mirror 4: solid_color_fragment_words from gfxstage/posoutputs.rs
    let mut solid_fs = vec![
        vop1(0x01, 0, 0),
        vop1(0x01, 1, 1),
        vop1(0x01, 2, 2),
        vop1(0x01, 3, 242),
    ];
    solid_fs.extend_from_slice(&exp_inst(0, 0xF, [0, 1, 2, 3], false, true, true));
    solid_fs.push(S_ENDPGM);
    let fs1_prog = build(&solid_fs, false);
    let fs1_root = RootBlock::layout(&[RootShape::Constants(4)], false).unwrap();
    let fs1_bindings = [
        (0, SgprBinding::Constant { field: 0, dword: 0 }),
        (1, SgprBinding::Constant { field: 0, dword: 1 }),
        (2, SgprBinding::Constant { field: 0, dword: 2 }),
    ];
    let fs1_mod =
        emit_fragment_root(&fs1_prog, &Io::default(), &fs1_root, &fs1_bindings).expect("solid_fs");
    let mut mem = std::collections::BTreeMap::new();
    let outs = eval_spirv_stage(&fs1_mod.words, &[1.0f32.to_bits(), 0, 0, 0], &mut mem, &[]);
    assert_eq!(
        outs[&(30, 0)],
        vec![1.0f32.to_bits(), 0, 0, 1.0f32.to_bits()]
    );

    // Mirror 5: flat_color_fragment_words from gfxstage/posoutputs.rs
    let mut flat_fs = vec![
        vintrp(2, 0, 0, 0, 2),
        vintrp(2, 1, 0, 1, 2),
        vintrp(2, 2, 0, 2, 2),
        vop1(0x01, 3, 242),
    ];
    flat_fs.extend_from_slice(&exp_inst(0, 0xF, [0, 1, 2, 3], false, true, true));
    flat_fs.push(S_ENDPGM);
    let fs2_prog = build(&flat_fs, false);
    let fs2_mod = emit_fragment_root(&fs2_prog, &Io::default(), &empty_root, &[]).expect("flat_fs");
    let mut mem = std::collections::BTreeMap::new();
    let outs = eval_spirv_stage(
        &fs2_mod.words,
        &[],
        &mut mem,
        &[(30, 0, [0, 1.0f32.to_bits(), 0, 1.0f32.to_bits()])],
    );
    assert_eq!(
        outs[&(30, 0)],
        vec![0, 1.0f32.to_bits(), 0, 1.0f32.to_bits()]
    );
}

#[test]
fn refuses_empty_packed_layer_viewport() {
    let layout = PositionOutputs::new().with_slot(
        1,
        [
            PosChannel::Scalar(PosSemantic::PointSize),
            PosChannel::Unused,
            PosChannel::PackedLayerViewport {
                layer: false,
                viewport: false,
            },
            PosChannel::Unused,
        ],
    );
    let widths = ParamWidths::default().with_position_outputs(layout);
    let empty_root = RootBlock::layout(&[], false).unwrap();

    for en in [0x4, 0x1] {
        let mut words = Vec::new();
        words.extend_from_slice(&exp_inst(12, 0xF, [0, 0, 0, 0], false, false, false));
        words.extend_from_slice(&exp_inst(13, en, [0, 0, 0, 0], false, true, false));
        words.push(S_ENDPGM);
        let prog = build(&words, false);
        let err = emit_vertex_root_with(
            &prog,
            &Io::default(),
            &empty_root,
            &[],
            VertexOptions::default(),
            &widths,
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                ShaderError::Unsupported {
                    what: "vertex output semantic",
                    ..
                }
            ),
            "unexpected error for en={en:#x}: {err:?}"
        );
    }
}

const M0: u32 = 124;
const ALL_ONES: u32 = 193;
const POISON: u32 = 0xDEAD_BEEF;

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0
}

const fn sendmsg(imm: u32) -> u32 {
    0xBF90_0000 | imm
}

const fn mbcnt_lo(vdst: u32, mask: u32) -> [u32; 2] {
    [0xD765_0000 | vdst, (128 << 9) | mask]
}

fn mesh_shape(group_size: u32, max_vertices: u32, max_primitives: u32) -> MeshShape {
    MeshShape {
        group_size,
        max_vertices,
        max_primitives,
        topology: MeshTopology::Triangles,
        lds_bytes: 0,
    }
}

fn mesh_root() -> (RootBlock, [(u8, SgprBinding); 1]) {
    let root = RootBlock::layout(&[RootShape::Constants(1)], false).expect("mesh root");
    (root, [(0, SgprBinding::Constant { field: 0, dword: 0 })])
}

/// One-wave32 mesh prologue: `m0 = s0`, `s_sendmsg 9`, `v1 = lane (0..31)`,
/// `v2 = float(v1)`, `v3 = float(v1) + 1.0`, `v4 = float(v1) * -1.0`,
/// `v5 = 2.0`, `v6 = 0.0`, `v7 = 1.0`, `v8 = prim(0,1,2) for lane 0`.
fn mesh_prologue_words() -> Vec<u32> {
    let mut w = vec![sop1(3, M0, 0), sendmsg(9)];
    w.extend(mbcnt_lo(1, ALL_ONES));
    w.extend([
        vop1(6, 2, 256 + 1), // v_cvt_f32_u32 v2, v1
        vop2(3, 3, 242, 2),  // v_add_f32 v3, 1.0, v2
        vop2(8, 4, 243, 2),  // v_mul_f32 v4, -1.0, v2
        vop1(1, 5, 244),     // v_mov_b32 v5, 2.0
        vop1(1, 6, 128),     // v_mov_b32 v6, 0.0
        vop1(1, 7, 242),     // v_mov_b32 v7, 1.0
        vop1(1, 8, 255),     // v_mov_b32 v8, lit(0x0020_0400)
        0x0020_0400,
    ]);
    w
}

#[test]
fn mesh_default_none_and_unallocated_keep_export_target_refusals() {
    let mut words = mesh_prologue_words();
    words.extend_from_slice(&exp_inst(12, 0xF, [2, 3, 6, 7], false, true, false));
    words.extend_from_slice(&exp_inst(13, 0x1, [5, 0, 0, 0], false, false, false));
    words.extend_from_slice(&exp_inst(20, 0x1, [8, 0, 0, 0], false, false, false));
    words.push(S_ENDPGM);
    let prog = build(&words, false);
    let (root, bindings) = mesh_root();
    let shape = mesh_shape(32, 4, 1);

    assert_eq!(
        refusal_what(emit_mesh_root(
            &prog,
            &Io::default(),
            &root,
            &bindings,
            shape,
            MeshOptions::default(),
        )),
        "mesh export target"
    );

    let unallocated = ParamWidths::default().with_position_outputs(PositionOutputs::new());
    assert_eq!(
        refusal_what(emit_mesh_root_with(
            &prog,
            &Io::default(),
            &root,
            &bindings,
            shape,
            MeshOptions::default(),
            &unallocated,
        )),
        "mesh export target"
    );

    // pos1 allocated (PointSize), pos3 unallocated: exporting pos3 keeps "mesh export target".
    let mut pos3_words = mesh_prologue_words();
    pos3_words.extend_from_slice(&exp_inst(12, 0xF, [2, 3, 6, 7], false, true, false));
    pos3_words.extend_from_slice(&exp_inst(15, 0x1, [5, 0, 0, 0], false, false, false));
    pos3_words.extend_from_slice(&exp_inst(20, 0x1, [8, 0, 0, 0], false, false, false));
    pos3_words.push(S_ENDPGM);
    let pos3_prog = build(&pos3_words, false);
    let psize_only = ParamWidths::default()
        .with_position_outputs(PositionOutputs::from_pa_cl_vs_out_cntl(0x0021_0000));
    assert_eq!(
        refusal_what(emit_mesh_root_with(
            &pos3_prog,
            &Io::default(),
            &root,
            &bindings,
            shape,
            MeshOptions::default(),
            &psize_only,
        )),
        "mesh export target"
    );
}

#[test]
fn mesh_refuses_unsupported_semantics_compressed_and_late_arm() {
    let mut words = mesh_prologue_words();
    words.extend_from_slice(&exp_inst(12, 0xF, [2, 3, 6, 7], false, true, false));
    words.extend_from_slice(&exp_inst(13, 0xF, [5, 2, 3, 4], false, false, false));
    words.extend_from_slice(&exp_inst(20, 0x1, [8, 0, 0, 0], false, false, false));
    words.push(S_ENDPGM);
    let prog = build(&words, false);
    let (root, bindings) = mesh_root();
    let shape = mesh_shape(32, 4, 1);

    let bad_layouts = [
        PositionOutputs::new().with_slot(
            1,
            [
                PosChannel::Scalar(PosSemantic::Layer),
                PosChannel::Unused,
                PosChannel::Unused,
                PosChannel::Unused,
            ],
        ),
        PositionOutputs::new().with_slot(
            1,
            [
                PosChannel::Scalar(PosSemantic::ViewportIndex),
                PosChannel::Unused,
                PosChannel::Unused,
                PosChannel::Unused,
            ],
        ),
        PositionOutputs::new().with_slot(
            1,
            [
                PosChannel::Unused,
                PosChannel::Unused,
                PosChannel::PackedLayerViewport {
                    layer: true,
                    viewport: true,
                },
                PosChannel::Unused,
            ],
        ),
        PositionOutputs::new().with_slot(
            1,
            [
                PosChannel::Scalar(PosSemantic::Unsupported),
                PosChannel::Unused,
                PosChannel::Unused,
                PosChannel::Unused,
            ],
        ),
        PositionOutputs::new().with_slot(4, [PosChannel::Unused; 4]),
        // Sparse gap in ClipDistance (0, 2 without 1)
        PositionOutputs::new().with_slot(
            1,
            [
                PosChannel::Scalar(PosSemantic::ClipDistance(0)),
                PosChannel::Scalar(PosSemantic::ClipDistance(2)),
                PosChannel::Unused,
                PosChannel::Unused,
            ],
        ),
        // Duplicate PointSize
        PositionOutputs::new()
            .with_slot(
                1,
                [
                    PosChannel::Scalar(PosSemantic::PointSize),
                    PosChannel::Unused,
                    PosChannel::Unused,
                    PosChannel::Unused,
                ],
            )
            .with_slot(
                2,
                [
                    PosChannel::Scalar(PosSemantic::PointSize),
                    PosChannel::Unused,
                    PosChannel::Unused,
                    PosChannel::Unused,
                ],
            ),
        // M + N > 8 (5 clip + 4 cull via ClipAndCull)
        PositionOutputs::from_pa_cl_vs_out_cntl(0x00C0_0F1F),
        // Layer / Viewport / EdgeFlag / KillFlag / reserved bits / inconsistent enable
        PositionOutputs::from_pa_cl_vs_out_cntl(0x0024_0000),
        PositionOutputs::from_pa_cl_vs_out_cntl(0x0028_0000),
        PositionOutputs::from_pa_cl_vs_out_cntl(0x012C_0000),
        PositionOutputs::from_pa_cl_vs_out_cntl(1 << 17),
        PositionOutputs::from_pa_cl_vs_out_cntl(1 << 20),
        PositionOutputs::from_pa_cl_vs_out_cntl(1 << 25),
        PositionOutputs::from_pa_cl_vs_out_cntl(1 << 16),
    ];
    for layout in bad_layouts {
        let widths = ParamWidths::default().with_position_outputs(layout);
        assert_eq!(
            refusal_what(emit_mesh_root_with(
                &prog,
                &Io::default(),
                &root,
                &bindings,
                shape,
                MeshOptions::default(),
                &widths,
            )),
            "mesh output semantic"
        );
    }

    // Compressed pos1 export keeps "mesh compressed export".
    let mut compr_words = mesh_prologue_words();
    compr_words.extend_from_slice(&exp_inst(12, 0xF, [2, 3, 6, 7], false, true, false));
    compr_words.extend_from_slice(&exp_inst(13, 0xF, [5, 0, 0, 0], true, false, false));
    compr_words.extend_from_slice(&exp_inst(20, 0x1, [8, 0, 0, 0], false, false, false));
    compr_words.push(S_ENDPGM);
    let compr_prog = build(&compr_words, false);
    let psize = ParamWidths::default()
        .with_position_outputs(PositionOutputs::from_pa_cl_vs_out_cntl(0x0021_0000));
    assert_eq!(
        refusal_what(emit_mesh_root_with(
            &compr_prog,
            &Io::default(),
            &root,
            &bindings,
            shape,
            MeshOptions::default(),
            &psize,
        )),
        "mesh compressed export"
    );

    // Late-form send arm exp pos1 keeps "mesh arm export".
    let mut late_arm_words = vec![
        0xD765_0001, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0x0001_00C1,
        0xD766_0001, // v_mbcnt_hi_u32_b32 v1, -1, v1
        (257 << 9) | 193,
        0x8000_0000 | (0x27 << 23) | (4 << 16) | (255 << 8) | 3, // s_bfe_u32 s4, s3, lit
        0x0004_0018,
        0x8000_0000 | (30 << 23) | (5 << 16) | ((128 + 6) << 8) | 4, // s_lshl_b32 s5, s4, 6
        vop1(1, 17, 5),                                              // v_mov_b32 v17, s5
        vop2(37, 19, 256 + 17, 1),                                   // v_add_nc_u32 v19, v17, v1
        sop1(0x24, 20, 126), // s_and_saveexec_b64 s[20:21], exec
        vop1(1, 5, 244),     // v_mov_b32 v5, 2.0
        vopc(0xD2, 128, 19), // v_cmpx_eq_u32 0, v19
        0xBF88_0004,         // s_cbranch_execz over send+arm(pos1)
        sop1(3, M0, 0),      // s_mov_b32 m0, s0
        sendmsg(9),          // s_sendmsg 9
    ];
    late_arm_words.extend_from_slice(&exp_inst(13, 0x1, [5, 0, 0, 0], false, false, false));
    late_arm_words.push(sop1(4, 126, 20)); // s_mov_b64 exec, s[20:21]
    late_arm_words.extend_from_slice(&exp_inst(12, 0xF, [5, 5, 5, 5], false, true, false));
    late_arm_words.push(S_ENDPGM);
    let late_prog = build(&late_arm_words, true);
    let mut late_io = Io::default();
    if let Some((_, v)) = late_prog.inputs.iter().find(|(r, _)| *r == Reg::S(3)) {
        late_io.inputs.push((*v, Input::MergedWaveInfo));
    }
    assert_eq!(
        refusal_what(emit_mesh_root_with(
            &late_prog,
            &late_io,
            &root,
            &bindings,
            mesh_shape(128, 128, 1),
            MeshOptions::default(),
            &psize,
        )),
        "mesh arm export"
    );
}

#[test]
fn mesh_point_size_clip_cull_dedup_and_flip_y_isolation() {
    // pos1.x = PointSize, pos2.xy = ClipDistance[0..2], pos2.zw = CullDistance[0..2]
    // PA_CL_VS_OUT_CNTL: CLIP 0..1 (0x03) | CULL 2..3 (0x0C << 8) | PSIZE (1<<16) | MISC (1<<21) | CCDIST0 (1<<22)
    let raw_cntl = 0x0061_0C03;
    let mut words = mesh_prologue_words();
    words.extend_from_slice(&exp_inst(12, 0xF, [2, 3, 6, 7], false, true, false));
    words.extend_from_slice(&exp_inst(13, 0x1, [5, 0, 0, 0], false, false, false));
    words.extend_from_slice(&exp_inst(14, 0xF, [2, 3, 4, 5], false, false, false));
    words.extend_from_slice(&exp_inst(20, 0x1, [8, 0, 0, 0], false, false, false));
    words.push(S_ENDPGM);
    let prog = build(&words, false);
    let (root, bindings) = mesh_root();
    let shape = mesh_shape(32, 4, 1);
    let widths = ParamWidths::default()
        .with_position_outputs(PositionOutputs::from_pa_cl_vs_out_cntl(raw_cntl));

    let module = emit_mesh_root_with(
        &prog,
        &Io::default(),
        &root,
        &bindings,
        shape,
        MeshOptions { flip_y: true },
        &widths,
    )
    .expect("mesh emit");
    dump_module("mesh_pos_psize_clip2_cull2", &module.words);

    let caps = capabilities(&module.words);
    assert!(caps.contains(&32) && caps.contains(&33));
    // Verify single OpTypeArray %float 2 deduplication: only one array of %float exists.
    let f32_id = instructions(&module.words)
        .into_iter()
        .find_map(|(op, ops)| (op == 22 && ops[1] == 32).then(|| ops[0]))
        .expect("f32 type");
    let f32_arrays: Vec<u32> = instructions(&module.words)
        .into_iter()
        .filter_map(|(op, ops)| (op == 28 && ops[1] == f32_id).then(|| ops[0]))
        .collect();
    assert_eq!(
        f32_arrays.len(),
        1,
        "Clip[2] and Cull[2] must share one OpTypeArray"
    );

    let outs = eval_mesh_group(&module.words, &[3 | (1 << 12)], 32, &[], POISON);
    let pos_words = &outs[&(11, 0)];
    // position_block = { vec4, f32, f32[2], f32[2] } => 9 dwords per vertex.
    assert_eq!(pos_words.len(), 4 * 9);
    for v in 0..3u32 {
        let off = (v as usize) * 9;
        let vf = v as f32;
        // pos0.y is flipped by flip_y: -(vf + 1.0), while pos2.y = vf + 1.0 is NOT flipped!
        assert_eq!(
            &pos_words[off..off + 9],
            &[
                vf.to_bits(),
                (-(vf + 1.0)).to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                2.0f32.to_bits(),
                vf.to_bits(),
                (vf + 1.0).to_bits(),
                (-vf).to_bits(),
                2.0f32.to_bits(),
            ]
        );
    }
    // Vertex 3 >= V' (3) stays POISON.
    assert_eq!(&pos_words[27..36], &[POISON; 9]);
}

#[test]
fn mesh_compacted_pos1_and_dual_clip_and_cull() {
    // Compacted pos1 = CCDIST0 (MISC=0), CLIP_DIST_ENA = 0b0101, CULL_DIST_ENA = 0b1011
    // slot 0: ClipAndCull { clip: 0, cull: 0 }
    // slot 1: CullDistance(1)
    // slot 2: ClipDistance(1)
    // slot 3: CullDistance(2)
    let raw_cntl = 0x0040_0B05;
    let mut words = mesh_prologue_words();
    words.extend_from_slice(&exp_inst(12, 0xF, [2, 3, 6, 7], false, true, false));
    words.extend_from_slice(&exp_inst(13, 0xF, [2, 3, 4, 5], false, false, false));
    words.extend_from_slice(&exp_inst(20, 0x1, [8, 0, 0, 0], false, false, false));
    words.push(S_ENDPGM);
    let prog = build(&words, false);
    let (root, bindings) = mesh_root();
    let widths = ParamWidths::default()
        .with_position_outputs(PositionOutputs::from_pa_cl_vs_out_cntl(raw_cntl));
    let module = emit_mesh_root_with(
        &prog,
        &Io::default(),
        &root,
        &bindings,
        mesh_shape(32, 4, 1),
        MeshOptions::default(),
        &widths,
    )
    .expect("dual clip/cull mesh");
    dump_module("mesh_pos_dual_clip_cull", &module.words);

    let outs = eval_mesh_group(&module.words, &[2 | (1 << 12)], 32, &[], POISON);
    let pos_words = &outs[&(11, 0)];
    // position_block = { vec4, Clip[2], Cull[3] } => 9 dwords per vertex.
    for v in 0..2u32 {
        let off = (v as usize) * 9;
        let vf = v as f32;
        assert_eq!(
            &pos_words[off..off + 9],
            &[
                vf.to_bits(),
                (vf + 1.0).to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                vf.to_bits(),         // Clip[0] = v2
                (-vf).to_bits(),      // Clip[1] = v4
                vf.to_bits(),         // Cull[0] = v2
                (vf + 1.0).to_bits(), // Cull[1] = v3
                2.0f32.to_bits(),     // Cull[2] = v5
            ]
        );
    }
    assert_eq!(&pos_words[18..27], &[POISON; 9]);
}

#[test]
fn mesh_partial_multi_partial_and_unwritten_lower_slot_zero_init() {
    let (root, bindings) = mesh_root();
    let shape = mesh_shape(32, 4, 1);

    // 1. Single partial exp pos1 (en = 0x1) on [ClipDistance(0), ClipDistance(1), Unused, Unused].
    //    ClipDistance[1] must zero-fill to 0.0f32, never stay POISON.
    let two_clip = PositionOutputs::from_pa_cl_vs_out_cntl(0x0040_0003);
    let mut single_partial = mesh_prologue_words();
    single_partial.extend_from_slice(&exp_inst(12, 0xF, [2, 3, 6, 7], false, true, false));
    single_partial.extend_from_slice(&exp_inst(13, 0x1, [5, 0, 0, 0], false, false, false));
    single_partial.extend_from_slice(&exp_inst(20, 0x1, [8, 0, 0, 0], false, false, false));
    single_partial.push(S_ENDPGM);
    let m1 = emit_mesh_root_with(
        &build(&single_partial, false),
        &Io::default(),
        &root,
        &bindings,
        shape,
        MeshOptions::default(),
        &ParamWidths::default().with_position_outputs(two_clip),
    )
    .expect("single partial");
    dump_module("mesh_pos_single_partial", &m1.words);
    let o1 = eval_mesh_group(&m1.words, &[2 | (1 << 12)], 32, &[], POISON);
    for v in 0..2 {
        let off = v * 6;
        assert_eq!(o1[&(11, 0)][off + 4], 2.0f32.to_bits());
        assert_eq!(o1[&(11, 0)][off + 5], 0.0f32.to_bits());
    }
    assert_eq!(&o1[&(11, 0)][12..18], &[POISON; 6]);

    // 2. Multi-partial exp pos1: first writes x (v3) under EXEC, second writes y (v5)
    //    only on lane 0 (v_cmpx_eq_u32 0, v1). init_fn must zero-init both channels so
    //    lane 1's ClipDistance[1] is 0.0f32 (never POISON) and lane 0 keeps both values.
    let mut multi_partial = mesh_prologue_words();
    multi_partial.extend_from_slice(&exp_inst(12, 0xF, [2, 3, 6, 7], false, false, false));
    multi_partial.extend_from_slice(&exp_inst(13, 0x1, [3, 0, 0, 0], false, false, false));
    multi_partial.push(vopc(0xD2, 128, 1)); // v_cmpx_eq_u32 0, v1
    multi_partial.extend_from_slice(&exp_inst(13, 0x2, [0, 5, 0, 0], false, true, false));
    multi_partial.extend_from_slice(&exp_inst(20, 0x1, [8, 0, 0, 0], false, false, false));
    multi_partial.push(S_ENDPGM);
    let m2 = emit_mesh_root_with(
        &build(&multi_partial, false),
        &Io::default(),
        &root,
        &bindings,
        shape,
        MeshOptions::default(),
        &ParamWidths::default().with_position_outputs(two_clip),
    )
    .expect("multi partial");
    dump_module("mesh_pos_multi_partial", &m2.words);
    let o2 = eval_mesh_group(&m2.words, &[2 | (1 << 12)], 32, &[], POISON);
    assert_eq!(o2[&(11, 0)][4], 1.0f32.to_bits());
    assert_eq!(o2[&(11, 0)][5], 2.0f32.to_bits());
    assert_eq!(o2[&(11, 0)][10], 2.0f32.to_bits());
    assert_eq!(o2[&(11, 0)][11], 0.0f32.to_bits());

    // 3. Unwritten lower slot: pos1 = ClipDistance(0..2) (unwritten), pos2 = ClipDistance(2) (written).
    let split_slots = PositionOutputs::new()
        .with_slot(
            1,
            [
                PosChannel::Scalar(PosSemantic::ClipDistance(0)),
                PosChannel::Scalar(PosSemantic::ClipDistance(1)),
                PosChannel::Unused,
                PosChannel::Unused,
            ],
        )
        .with_slot(
            2,
            [
                PosChannel::Scalar(PosSemantic::ClipDistance(2)),
                PosChannel::Unused,
                PosChannel::Unused,
                PosChannel::Unused,
            ],
        );
    let mut unwritten_lower = mesh_prologue_words();
    unwritten_lower.extend_from_slice(&exp_inst(12, 0xF, [2, 3, 6, 7], false, true, false));
    unwritten_lower.extend_from_slice(&exp_inst(14, 0x1, [5, 0, 0, 0], false, false, false));
    unwritten_lower.extend_from_slice(&exp_inst(20, 0x1, [8, 0, 0, 0], false, false, false));
    unwritten_lower.push(S_ENDPGM);
    let m3 = emit_mesh_root_with(
        &build(&unwritten_lower, false),
        &Io::default(),
        &root,
        &bindings,
        shape,
        MeshOptions::default(),
        &ParamWidths::default().with_position_outputs(split_slots),
    )
    .expect("unwritten lower slot");
    dump_module("mesh_pos_unwritten_lower", &m3.words);
    let o3 = eval_mesh_group(&m3.words, &[2 | (1 << 12)], 32, &[], POISON);
    for v in 0..2 {
        let off = v * 7;
        assert_eq!(o3[&(11, 0)][off + 4], 0.0f32.to_bits());
        assert_eq!(o3[&(11, 0)][off + 5], 0.0f32.to_bits());
        assert_eq!(o3[&(11, 0)][off + 6], 2.0f32.to_bits());
    }
}

#[test]
fn mesh_multi_wave_join_and_late_join_pos_outputs() {
    let (root, bindings) = mesh_root();
    let widths = ParamWidths::default()
        .with_position_outputs(PositionOutputs::from_pa_cl_vs_out_cntl(0x0040_0201));
    let shape = mesh_shape(128, 128, 1);

    // 1. Entry-elected join form (two wave64s, wave_index == 1 sends).
    let mut join_words = vec![
        0x8000_0000 | (0x27 << 23) | (4 << 16) | (255 << 8) | 3, // s_bfe_u32 s4, s3, lit
        0x0004_0018,                                             // bits 27:24
        0xBF00_0000 | (6 << 16) | ((128 + 1) << 8) | 4,          // s_cmp_eq_u32 s4, 1
        0xBF84_0002,                                             // s_cbranch_scc0 over send
        sop1(3, M0, 0),                                          // s_mov_b32 m0, s0
        sendmsg(9),                                              // s_sendmsg 9
        0xD765_0001,                                             // v_mbcnt_lo_u32_b32 v1, -1, 0
        0x0001_00C1,
        0xD766_0001, // v_mbcnt_hi_u32_b32 v1, -1, v1
        (257 << 9) | 193,
        vop1(1, 17, 4),           // v_mov_b32 v17, s4
        vop2(26, 17, 134, 17),    // v_lshlrev_b32 v17, 6, v17
        vop2(37, 1, 256 + 17, 1), // v_add_nc_u32 v1, v17, v1
        vop1(6, 2, 256 + 1),      // v_cvt_f32_u32 v2, v1
        vop1(1, 3, 242),          // v_mov_b32 v3, 1.0
        vop1(1, 4, 128),          // v_mov_b32 v4, 0.0
        vop1(1, 5, 243),          // v_mov_b32 v5, -1.0
        vop1(1, 8, 255),
        0x0020_0400,
    ];
    join_words.extend_from_slice(&exp_inst(12, 0xF, [2, 3, 4, 3], false, true, false));
    join_words.extend_from_slice(&exp_inst(13, 0x3, [2, 5, 0, 0], false, false, false));
    join_words.extend_from_slice(&exp_inst(20, 0x1, [8, 0, 0, 0], false, false, false));
    join_words.push(S_ENDPGM);
    let join_prog = build(&join_words, true);
    let mut join_io = Io::default();
    if let Some((_, v)) = join_prog.inputs.iter().find(|(r, _)| *r == Reg::S(3)) {
        join_io.inputs.push((*v, Input::MergedWaveInfo));
    }
    let join_mod = emit_mesh_root_with(
        &join_prog,
        &join_io,
        &root,
        &bindings,
        shape,
        MeshOptions::default(),
        &widths,
    )
    .expect("entry join pos1");
    dump_module("mesh_pos_entry_join", &join_mod.words);
    let outs = eval_mesh_group(&join_mod.words, &[70 | (1 << 12)], 128, &[], POISON);
    let pos_words = &outs[&(11, 0)];
    assert_eq!(pos_words.len(), 128 * 6);
    for v in 0..70u32 {
        let off = (v as usize) * 6;
        assert_eq!(pos_words[off + 4], (v as f32).to_bits());
        assert_eq!(pos_words[off + 5], (-1.0f32).to_bits());
    }
    assert_eq!(&pos_words[70 * 6..71 * 6], &[POISON; 6]);

    // 2. Late-elected join form (two wave64s, elected = 70, exp pos1 after join).
    let mut late_words = vec![
        0xD765_0001,
        0x0001_00C1,
        0xD766_0001,
        (257 << 9) | 193,
        0x8000_0000 | (0x27 << 23) | (4 << 16) | (255 << 8) | 3,
        0x0004_0018,
        0x8000_0000 | (30 << 23) | (5 << 16) | ((128 + 6) << 8) | 4,
        vop1(1, 17, 5),
        vop2(37, 19, 256 + 17, 1),
        sop1(0x24, 20, 126),
        vopc(0xD2, 255, 19),
        70,
        0xBF88_0002,
        sop1(3, M0, 0),
        sendmsg(9),
        sop1(4, 126, 20),
        vop1(6, 2, 256 + 19),
        vop1(1, 3, 242),
        vop1(1, 4, 128),
        vop1(1, 5, 243),
        vop1(1, 8, 255),
        0x0020_0400,
    ];
    late_words.extend_from_slice(&exp_inst(12, 0xF, [2, 3, 4, 3], false, true, false));
    late_words.extend_from_slice(&exp_inst(13, 0x3, [2, 5, 0, 0], false, false, false));
    late_words.extend_from_slice(&exp_inst(20, 0x1, [8, 0, 0, 0], false, false, false));
    late_words.push(S_ENDPGM);
    let late_prog = build(&late_words, true);
    let mut late_io = Io::default();
    if let Some((_, v)) = late_prog.inputs.iter().find(|(r, _)| *r == Reg::S(3)) {
        late_io.inputs.push((*v, Input::MergedWaveInfo));
    }
    let late_mod = emit_mesh_root_with(
        &late_prog,
        &late_io,
        &root,
        &bindings,
        shape,
        MeshOptions::default(),
        &widths,
    )
    .expect("late join pos1");
    dump_module("mesh_pos_late_join", &late_mod.words);
    assert_eq!(late_mod.required_subgroup_size, Some(64));
    let layout = super::SubgroupLayout {
        width: 64,
        reversed: false,
    };
    let late_outs = super::eval_mesh_group_subgroups(
        &late_mod.words,
        &[75 | (1 << 12)],
        128,
        &[],
        POISON,
        layout,
    );
    let late_pos = &late_outs[&(11, 0)];
    for v in 0..75u32 {
        let off = (v as usize) * 6;
        assert_eq!(late_pos[off + 4], (v as f32).to_bits());
        assert_eq!(late_pos[off + 5], (-1.0f32).to_bits());
    }
    assert_eq!(&late_pos[75 * 6..76 * 6], &[POISON; 6]);
}

#[test]
fn gfxstage_pos_outputs_mesh_demo_shader_matches_interpreter() {
    // Mirror 6: clip_cull_mesh from gfxstage/posoutputs.rs (word-for-word).
    let mut words = vec![
        sop1(3, M0, 3),
        0xBF90_0009,
        0xD765_0001,
        (128 << 9) | ALL_ONES,
        vop1(1, 2, 129),
        vop2(26, 2, 256 + 1, 2),
        vop1(1, 6, 128),
        vop1(1, 7, 242),
        vop2(27, 3, 128 + 22, 2),
        vopc(0xC5, 128, 3),
        vop2(1, 3, 243, 7),
        vop2(27, 4, 128 + 52, 2),
        vopc(0xC5, 128, 4),
        vop2(1, 4, 243, 7),
        vopc(0xC4, 128 + 3, 1),
        vop2(1, 5, 243, 7),
        vop1(1, 8, 255),
        0x0020_0400,
        vopc(0xC2, 128, 1),
        vop2(1, 8, 255, 8),
        0x0050_1003,
    ];
    words.extend_from_slice(&exp_inst(12, 0xF, [3, 4, 6, 7], false, true, false));
    words.extend_from_slice(&exp_inst(13, 0x3, [3, 5, 0, 0], false, false, false));
    words.extend_from_slice(&exp_inst(20, 0x1, [8, 0, 0, 0], false, false, false));
    words.push(S_ENDPGM);
    let prog = build(&words, false);
    let root = RootBlock::layout(&[RootShape::Constants(4)], false).unwrap();
    let bindings = [(3, SgprBinding::Constant { field: 0, dword: 3 })];
    let shape = mesh_shape(32, 6, 2);
    let widths = ParamWidths::default()
        .with_position_outputs(PositionOutputs::from_pa_cl_vs_out_cntl(0x0040_0201));
    let module = emit_mesh_root_with(
        &prog,
        &Io::default(),
        &root,
        &bindings,
        shape,
        MeshOptions::default(),
        &widths,
    )
    .expect("clip_cull_mesh");
    dump_module("mesh_pos_demo_clip_cull", &module.words);

    let push = [1.0f32.to_bits(), 0, 0, 6 | (2 << 12)];
    let outs = eval_mesh_group(&module.words, &push, 32, &[], POISON);
    assert_eq!(outs[&MESH_COUNTS_KEY], vec![6, 2]);
    assert_eq!(outs[&(11, 5296)], vec![0, 1, 2, 3, 4, 5]);
    let expected: [[f32; 3]; 6] = [
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
    ];
    for (v, [x, y, cull]) in expected.into_iter().enumerate() {
        let off = v * 6;
        assert_eq!(
            &outs[&(11, 0)][off..off + 6],
            &[
                x.to_bits(),
                y.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                x.to_bits(),
                cull.to_bits(),
            ]
        );
    }
}
