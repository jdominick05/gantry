//! Unit tests for `emit_vertex_root`, `emit_fragment_root`, `v_interp_*`,
//! `exp`, `s_wqm_b64`, `OpDemoteToHelperInvocation`, and WQM side-effect guards.

use super::*;
use crate::io::{Barycentric, Input, Io};

const S_ENDPGM: u32 = 0xBF81_0000;
const EXEC_LO: u32 = 126;

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0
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

fn input_of(program: &Program, reg: Reg) -> Value {
    program
        .inputs
        .iter()
        .find(|(r, _)| *r == reg)
        .map(|(_, v)| *v)
        .unwrap_or_else(|| panic!("missing program input {reg:?}"))
}

fn has_decoration(insts: &[(u32, &[u32])], id: u32, dec: u32, arg: Option<u32>) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_DECORATE
            && ops.first() == Some(&id)
            && ops.get(1) == Some(&dec)
            && arg.is_none_or(|a| ops.get(2) == Some(&a))
    })
}

#[test]
fn vertex_root_lowers_builtins_attributes_flip_y_and_root_memory() {
    // Vertex shader reading:
    //   v0 = VertexId, v1 = InstanceId, v2 = Attr(row 0, ch 0), v3 = Attr(row 0, ch 1)
    //   s[0:1] = TableLo/Hi -> s_load_dwordx2 s[4:5], s[0:1], 0 -> global_load_dword v6, v5, s[4:5]
    //   s[2:3] (via s2 constant) -> v_add_f32 v2, v2, s2
    //   exp pos0 v2, v3, v6, v4 (en = 0xF, done)
    //   exp param0 v0, v1, off, off (en = 0x3)
    let mut words = vec![
        0xF404_0100u32, // s_load_dwordx2 s[4:5], s[0:1], null
        0xFA00_0000,
        0x7E0A_0280, // v_mov_b32 v5, 0
        0xDC30_8000, // global_load_dword v6, v5, s[4:5]
        0x0604_0005,
        0x0604_0402, // v_add_f32 v2, s2, v2
        0x7E08_02F2, // v_mov_b32 v4, 1.0
    ];
    words.extend_from_slice(&exp_inst(12, 0xF, 2, 3, 6, 4, false, true, false));
    words.extend_from_slice(&exp_inst(32, 0x3, 0, 1, 0, 0, false, false, false));
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let io = Io {
        inputs: vec![
            (input_of(&program, Reg::V(0)), Input::VertexId),
            (input_of(&program, Reg::V(1)), Input::InstanceId),
            (
                input_of(&program, Reg::V(2)),
                Input::Attribute { row: 0, channel: 0 },
            ),
            (
                input_of(&program, Reg::V(3)),
                Input::Attribute { row: 0, channel: 1 },
            ),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Table(1), RootShape::Constants(1)], false)
        .expect("root layout");
    let bindings = [
        (0u8, SgprBinding::TableLo { field: 0, range: 0 }),
        (1u8, SgprBinding::TableHi { field: 0, range: 0 }),
        (2u8, SgprBinding::Constant { field: 1, dword: 0 }),
    ];

    for (flip_y, tag) in [(false, "vs_no_flip"), (true, "vs_flip_y")] {
        let module = emit_vertex_root(&program, &io, &root, &bindings, VertexOptions { flip_y })
            .expect("emit vertex");
        dump_module(tag, &module.words);
        let insts = instructions(&module.words);
        let entry = insts
            .iter()
            .find(|(op, _)| *op == OP_ENTRY_POINT)
            .map(|(_, ops)| *ops)
            .expect("entry");
        assert_eq!(entry[0], 0, "Vertex execution model");

        // BuiltIn Position (0), VertexIndex (42), InstanceIndex (43), Location(0) in/out.
        let out_vars: Vec<u32> = insts
            .iter()
            .filter(|(op, ops)| *op == OP_VARIABLE && ops.get(2) == Some(&STORAGE_OUTPUT))
            .map(|(_, ops)| ops[1])
            .collect();
        assert_eq!(out_vars.len(), 2);
        assert!(
            out_vars
                .iter()
                .any(|&id| has_decoration(&insts, id, 11, Some(0)))
        );
        assert!(out_vars.iter().any(|&id| has_decoration(
            &insts,
            id,
            DECORATION_LOCATION,
            Some(0)
        )));
        assert!(insts.iter().any(|(op, ops)| *op == OP_VARIABLE
            && ops.get(2) == Some(&1)
            && has_decoration(&insts, ops[1], 11, Some(42))));
        assert!(insts.iter().any(|(op, ops)| *op == OP_VARIABLE
            && ops.get(2) == Some(&1)
            && has_decoration(&insts, ops[1], 11, Some(43))));

        let mut mem = std::collections::BTreeMap::from([
            (0x1_0000, 0x2_0000),
            (0x1_0004, 0),
            (0x2_0000, 0.5f32.to_bits()),
        ]);
        let push = [0x1_0000, 0, 0.5f32.to_bits()];
        let io_in = [
            (11, 42, [7, 0, 0, 0]),
            (11, 43, [9, 0, 0, 0]),
            (30, 0, [0.25f32.to_bits(), (-0.75f32).to_bits(), 0, 0]),
        ];
        let outs = eval_spirv_stage(&module.words, &push, &mut mem, &io_in);
        let expected_y = if flip_y { 0.75f32 } else { -0.75f32 };
        assert_eq!(
            outs[&(11, 0)],
            vec![
                0.75f32.to_bits(),
                expected_y.to_bits(),
                0.5f32.to_bits(),
                1.0f32.to_bits(),
            ],
            "flip_y={flip_y}"
        );
        assert_eq!(outs[&(30, 0)], vec![7, 9, 0, 0]);
    }
}

#[test]
fn fragment_root_lowers_interp_modes_builtins_compressed_mrt_and_frag_depth() {
    // Fragment shader:
    //   v0, v1 = PerspectiveCenter i, j
    //   v2, v3 = LinearCentroid i, j
    //   v4, v5 = PerspectiveSample i, j
    //   v6 = FragCoord.x, v7 = FrontFace
    //   attr0.x (smooth), attr1.y (noperspective centroid), attr2.z (sample), attr3.w (flat)
    //   exp mrt0 v8, v9, v10, v11 (32-bit float)
    //   exp mrt1 v8, v8, v9, v9 compr (en = 0xD -> ch0, ch2, ch3)
    //   exp mrtz v6 (done)
    let mut words = vec![
        vintrp(0, 8, 0, 0, 0),  // v_interp_p1_f32 v8, v0, attr0.x
        vintrp(1, 8, 0, 0, 1),  // v_interp_p2_f32 v8, v1, attr0.x
        vintrp(0, 9, 1, 1, 2),  // v_interp_p1_f32 v9, v2, attr1.y
        vintrp(1, 9, 1, 1, 3),  // v_interp_p2_f32 v9, v3, attr1.y
        vintrp(0, 10, 2, 2, 4), // v_interp_p1_f32 v10, v4, attr2.z
        vintrp(1, 10, 2, 2, 5), // v_interp_p2_f32 v10, v5, attr2.z
        vintrp(2, 11, 3, 3, 2), // v_interp_mov_f32 v11, p0, attr3.w
        vintrp(2, 12, 3, 1, 2), // v_interp_mov_f32 v12, p0, attr3.y (packed f16x2 payload)
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, 8, 9, 10, 11, false, false, false));
    words.extend_from_slice(&exp_inst(1, 0xD, 8, 12, 0, 0, true, false, false));
    words.extend_from_slice(&exp_inst(2, 0xF, 7, 7, 7, 7, false, false, false));
    words.extend_from_slice(&exp_inst(8, 0x1, 6, 0, 0, 0, false, true, false));
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let io = Io {
        inputs: vec![
            (
                input_of(&program, Reg::V(0)),
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 0,
                },
            ),
            (
                input_of(&program, Reg::V(1)),
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 1,
                },
            ),
            (
                input_of(&program, Reg::V(2)),
                Input::Barycentric {
                    kind: Barycentric::LinearCentroid,
                    index: 0,
                },
            ),
            (
                input_of(&program, Reg::V(3)),
                Input::Barycentric {
                    kind: Barycentric::LinearCentroid,
                    index: 1,
                },
            ),
            (
                input_of(&program, Reg::V(4)),
                Input::Barycentric {
                    kind: Barycentric::PerspectiveSample,
                    index: 0,
                },
            ),
            (
                input_of(&program, Reg::V(5)),
                Input::Barycentric {
                    kind: Barycentric::PerspectiveSample,
                    index: 1,
                },
            ),
            (input_of(&program, Reg::V(6)), Input::Position(0)),
            (input_of(&program, Reg::V(7)), Input::FrontFace),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[], false).expect("empty root");
    let module = emit_fragment_root(&program, &io, &root, &[]).expect("emit fragment");
    dump_module("fs_interp_mrt_depth", &module.words);

    let insts = instructions(&module.words);
    // Capabilities: SampleRateShading (35); ExecutionMode OriginUpperLeft (7) & DepthReplacing (12).
    assert!(
        insts
            .iter()
            .any(|(op, ops)| *op == OP_CAPABILITY && ops == &[35])
    );
    assert!(
        insts
            .iter()
            .any(|(op, ops)| *op == OP_EXECUTION_MODE && ops[1] == 7)
    );
    assert!(
        insts
            .iter()
            .any(|(op, ops)| *op == OP_EXECUTION_MODE && ops[1] == 12)
    );

    let in_vars: Vec<u32> = insts
        .iter()
        .filter(|(op, ops)| *op == OP_VARIABLE && ops.get(2) == Some(&1))
        .map(|(_, ops)| ops[1])
        .collect();
    let find_loc = |loc: u32| {
        in_vars
            .iter()
            .copied()
            .find(|&id| has_decoration(&insts, id, DECORATION_LOCATION, Some(loc)))
            .expect("location var")
    };
    let a1 = find_loc(1);
    assert!(has_decoration(&insts, a1, 13, None), "NoPerspective");
    assert!(has_decoration(&insts, a1, 16, None), "Centroid");
    let a2 = find_loc(2);
    assert!(has_decoration(&insts, a2, 17, None), "Sample");
    let a3 = find_loc(3);
    assert!(has_decoration(&insts, a3, 14, None), "Flat");
    assert!(
        in_vars
            .iter()
            .any(|&id| has_decoration(&insts, id, 11, Some(15)))
    ); // FragCoord
    assert!(
        in_vars
            .iter()
            .any(|&id| has_decoration(&insts, id, 11, Some(17)))
    ); // FrontFacing

    let mut mem = std::collections::BTreeMap::new();
    let base_in = |front_face: u32| {
        vec![
            (30, 0, [0x4000_3C00, 0, 0, 0]), // (1.0f16, 2.0f16)
            (30, 1, [0, 0x3E80_0000, 0, 0]),
            (30, 2, [0, 0, 0x3F40_0000, 0]),
            (30, 3, [0, 0x4200_3800, 0, 0x3FA0_0000]), // y=(0.5f16, 3.0f16), w=1.25
            (11, 15, [0.4f32.to_bits(), 0, 0, 0]),
            (11, 17, [front_face, 0, 0, 0]),
        ]
    };
    let outs_front = eval_spirv_stage(&module.words, &[], &mut mem, &base_in(1));
    assert_eq!(
        outs_front[&(30, 0)],
        vec![0x4000_3C00, 0x3E80_0000, 0x3F40_0000, 0x3FA0_0000]
    );
    assert_eq!(
        outs_front[&(30, 1)],
        vec![
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            0.5f32.to_bits(),
            3.0f32.to_bits(),
        ]
    );
    assert_eq!(outs_front[&(30, 2)], vec![u32::MAX; 4]);
    assert_eq!(outs_front[&(11, 22)], vec![0.4f32.to_bits()]);

    let outs_back = eval_spirv_stage(&module.words, &[], &mut mem, &base_in(0));
    assert_eq!(outs_back[&(30, 2)], vec![0; 4]);
}

#[test]
fn wqm_bracketed_image_sample_and_divergent_cmpx_arithmetic_emit_cleanly() {
    // Straight-line WQM bracket + divergent v_cmpx_lt_f32 + v_log_f32 / v_exp_f32 inside WQM:
    //   s_mov_b64 s[12:13], exec
    //   s_wqm_b64 exec, exec
    //   v_interp_p1_f32 v4, v0, attr0.x
    //   v_interp_p2_f32 v4, v1, attr0.x
    //   v_interp_p1_f32 v5, v0, attr0.y
    //   v_interp_p2_f32 v5, v1, attr0.y
    //   image_sample v[6:9], v[4:5], s[0:7], s[8:11] dmask:0xf dim:2D
    //   s_mov_b64 s[14:15], exec
    //   v_cmpx_lt_f32 0.5, v6
    //   v_log_f32 v6, v6
    //   s_andn2_b64 exec, s[14:15], exec
    //   v_exp_f32 v6, v6
    //   s_mov_b64 exec, s[14:15]
    //   s_and_b64 exec, exec, s[12:13]
    //   exp mrt0 v6, v7, v8, v9 done vm
    //   s_endpgm
    let mut words = vec![
        sop1(0x04, 12, EXEC_LO),      // s_mov_b64 s[12:13], exec
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec
        vintrp(0, 4, 0, 0, 0),        // v_interp_p1_f32 v4, v0, attr0.x
        vintrp(1, 4, 0, 0, 1),        // v_interp_p2_f32 v4, v1, attr0.x
        vintrp(0, 5, 0, 1, 0),        // v_interp_p1_f32 v5, v0, attr0.y
        vintrp(1, 5, 0, 1, 1),        // v_interp_p2_f32 v5, v1, attr0.y
        0xF080_0F08,                  // image_sample v[6:9], v[4:5], s[0:7], s[8:11]
        0x0040_0604,
        sop1(0x04, 14, EXEC_LO),          // s_mov_b64 s[14:15], exec
        vopc(0x11, 240, 6),               // v_cmpx_lt_f32 0.5, v6
        vop1(0x27, 6, 6),                 // v_log_f32 v6, v6
        sop2(0x15, EXEC_LO, 14, EXEC_LO), // s_andn2_b64 exec, s[14:15], exec
        vop1(0x25, 6, 6),                 // v_exp_f32 v6, v6
        sop1(0x04, EXEC_LO, 14),          // s_mov_b64 exec, s[14:15]
        sop2(0x0F, EXEC_LO, EXEC_LO, 12), // s_and_b64 exec, exec, s[12:13]
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, 6, 7, 8, 9, false, true, true));
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let io = Io {
        inputs: vec![
            (
                input_of(&program, Reg::V(0)),
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 0,
                },
            ),
            (
                input_of(&program, Reg::V(1)),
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
    let root = RootBlock::layout(&[RootShape::Constants(12)], false).expect("root");
    let bindings: Vec<(u8, SgprBinding)> = (0..12)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    let module = emit_fragment_root(&program, &io, &root, &bindings).expect("wqm fragment");
    dump_module("fs_wqm_sample_cmpx", &module.words);

    let ops = opcodes(&module.words);
    assert!(ops.contains(&OP_IMAGE_SAMPLE_IMPLICIT_LOD));
    // Straight-line WQM does not need QuadSwap or DemoteToHelperInvocation.
    assert!(!ops.contains(&OP_GROUP_NON_UNIFORM_QUAD_SWAP));
    assert!(!ops.contains(&5380));
}

#[test]
fn discard_before_wqm_and_exp_null_emit_demote_to_helper_never_kill() {
    // Discard-before-WQM:
    //   v_interp_p1_f32 v2, v0, attr0.x
    //   v_interp_p2_f32 v2, v1, attr0.x
    //   v_cmpx_gt_f32 v2, 0.5         ; discard lanes where v2 <= 0.5
    //   s_mov_b64 s[12:13], exec
    //   s_wqm_b64 exec, exec          ; widen quad for implicit LOD!
    //   v_mov_b32 v3, 0.5
    //   image_sample v[4:7], v[2:3], s[0:7], s[8:11] dmask:0xf dim:2D
    //   s_and_b64 exec, exec, s[12:13]
    //   exp mrt0 v4, v5, v6, v7 done vm
    //   s_endpgm
    let mut words = vec![
        vintrp(0, 2, 0, 0, 0),  // v_interp_p1_f32 v2, v0, attr0.x
        vintrp(1, 2, 0, 0, 1),  // v_interp_p2_f32 v2, v1, attr0.x
        vopc(0x14, 256 + 2, 2), // v_cmpx_gt_f32 v2, v2 (or 0.5)
    ];
    words[2] = vopc(0x14, 240, 2); // v_cmpx_gt_f32 0.5, v2
    words.extend_from_slice(&[
        sop1(0x04, 12, EXEC_LO),      // s_mov_b64 s[12:13], exec
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec
        0x7E06_02F0,                  // v_mov_b32 v3, 0.5
        0xF080_0F08,                  // image_sample v[4:7], v[2:3], s[0:7], s[8:11]
        0x0040_0402,
        sop2(0x0F, EXEC_LO, EXEC_LO, 12), // s_and_b64 exec, exec, s[12:13]
    ]);
    words.extend_from_slice(&exp_inst(0, 0xF, 4, 5, 6, 7, false, true, true));
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let io = Io {
        inputs: vec![
            (
                input_of(&program, Reg::V(0)),
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 0,
                },
            ),
            (
                input_of(&program, Reg::V(1)),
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
    let root = RootBlock::layout(&[RootShape::Constants(12)], false).expect("root");
    let bindings: Vec<(u8, SgprBinding)> = (0..12)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    let module = emit_fragment_root(&program, &io, &root, &bindings).expect("discard before wqm");
    dump_module("fs_discard_before_wqm", &module.words);
    assert!(
        assert_function_controls("fs_discard_before_wqm", &module.words).1 >= 1,
        "demote helper must carry DontInline"
    );

    let ops = opcodes(&module.words);
    let insts = instructions(&module.words);
    assert!(
        insts
            .iter()
            .any(|(op, ops)| *op == OP_CAPABILITY && ops == &[5379])
    );
    assert!(ops.contains(&5380), "OpDemoteToHelperInvocation");
    assert!(ops.contains(&OP_GROUP_NON_UNIFORM_QUAD_SWAP));
    assert!(ops.contains(&OP_IMAGE_SAMPLE_IMPLICIT_LOD));
    assert!(!ops.contains(&228), "must not emit OpTerminateInvocation");
    assert!(!ops.contains(&252), "must not emit OpKill");

    // Also verify `exp null done`:
    // (a) with all lanes active: active fragments are preserved (no OpDemoteToHelperInvocation).
    let mut null_words = exp_inst(9, 0x0, 0, 0, 0, 0, false, true, false).to_vec();
    null_words.push(S_ENDPGM);
    let empty_root = RootBlock::layout(&[], false).expect("empty root");
    let null_active = emit_fragment_root(&build(&null_words, false), &no_io(), &empty_root, &[])
        .expect("exp null active");
    dump_module("fs_exp_null_active", &null_active.words);
    let active_ops = opcodes(&null_active.words);
    assert!(!active_ops.contains(&5380), "must keep active fragments");
    assert!(!active_ops.contains(&228));
    assert!(!active_ops.contains(&252));
    assert!(
        !instructions(&null_active.words)
            .iter()
            .any(|(op, ops)| *op == OP_CAPABILITY && *ops == &[5379])
    );

    // (b) with narrowed EXEC (`v_cmpx_lt_f32`): inactive lanes are demoted via OpDemoteToHelperInvocation.
    let mut null_narrow_words = vec![0x7E04_02F2, vopc(0x11, 240, 2)];
    null_narrow_words.extend_from_slice(&exp_inst(9, 0x0, 0, 0, 0, 0, false, true, false));
    null_narrow_words.push(S_ENDPGM);
    let null_narrow = emit_fragment_root(
        &build(&null_narrow_words, false),
        &no_io(),
        &empty_root,
        &[],
    )
    .expect("exp null narrow");
    dump_module("fs_exp_null_demote", &null_narrow.words);
    let narrow_ops = opcodes(&null_narrow.words);
    assert!(narrow_ops.contains(&5380));
    assert!(!narrow_ops.contains(&228));
    assert!(!narrow_ops.contains(&252));
    assert!(
        instructions(&null_narrow.words)
            .iter()
            .any(|(op, ops)| *op == OP_CAPABILITY && *ops == &[5379])
    );
}

#[test]
fn side_effects_inside_wqm_emit_and_ds_write_still_refuses() {
    let root = RootBlock::layout(&[RootShape::Constants(4)], false).expect("root");
    let bindings: Vec<(u8, SgprBinding)> = (0..4)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();

    // Helper: wrap body words inside `s_wqm_b64 exec, exec ... s_endpgm`.
    // The widening's source is the entry EXEC, so the exact counterpart is
    // that value and the side effects below translate (#391); the value
    // behaviour under a narrowed exact mask is in `wqm_side.rs`.
    let check_wqm = |tag: &str, inner: &[u32], expected: Option<&'static str>| {
        let mut words = vec![sop1(0x0A, EXEC_LO, EXEC_LO), 0x7E00_0280, 0x7E02_0280];
        words.extend_from_slice(inner);
        words.push(S_ENDPGM);
        let prog = build(&words, false);
        match (
            emit_fragment_root(&prog, &no_io(), &root, &bindings),
            expected,
        ) {
            (Ok(module), None) => dump_module(tag, &module.words),
            (Err(ShaderError::Unsupported { what, .. }), Some(expected)) => {
                assert_eq!(what, expected)
            }
            (Ok(_), Some(expected)) => panic!("expected Unsupported({expected}), got a module"),
            (Err(other), Some(_)) => panic!("expected Unsupported, got {other:?}"),
            (Err(other), None) => panic!("expected a module, got {other:?}"),
        }
    };

    // 1. `exp mrt0` inside WQM (before restoring EXEC)
    check_wqm(
        "fs_wqm_side_exp",
        &exp_inst(0, 0xF, 0, 0, 0, 0, false, true, true),
        None,
    );
    // 2. `global_store_dword v0, v1, s[0:1]` inside WQM
    check_wqm(
        "fs_wqm_side_global_store",
        &[0xDC70_8000, 0x0000_0100],
        None,
    );
    // 3. `buffer_store_dword v1, v0, s[0:3], null offen` inside WQM
    check_wqm(
        "fs_wqm_side_buffer_store",
        &[
            mubuf_word(0x1C, 1, 0, 0, 0, true)[0],
            mubuf_word(0x1C, 1, 0, 0, 0, true)[1],
        ],
        None,
    );
    // 4. `image_store v[0:3], v[0:1], s[0:7]` inside WQM
    check_wqm("fs_wqm_side_image_store", &[0xF020_0F08, 0x0000_0000], None);
    // 5. `buffer_atomic_add v1, v0, s[0:3], null offen` inside WQM
    check_wqm(
        "fs_wqm_side_buffer_atomic",
        &[
            mubuf_word(0x32, 1, 0, 0, 0, true)[0],
            mubuf_word(0x32, 1, 0, 0, 0, true)[1],
        ],
        None,
    );
    // 6. `ds_write_b32 v0, v1` inside WQM -> refused (no LDS in this stage)
    check_wqm(
        "fs_wqm_side_ds",
        &[0xD834_0000, 0x0000_0100],
        Some("lds in non-compute stage"),
    );

    // Read-only `s_buffer_load_dword` and `buffer_load_dword` inside WQM ARE allowed!
    let mut ro_words = vec![
        sop1(0x04, 12, EXEC_LO),
        sop1(0x0A, EXEC_LO, EXEC_LO),
        0x7E00_0280, // v0 = 0
        0xF420_0100, // s_buffer_load_dword s4, s[0:3], null
        0xFA00_0000,
        mubuf_word(0x0C, 1, 0, 0, 0, true)[0],
        mubuf_word(0x0C, 1, 0, 0, 0, true)[1],
        sop2(0x0F, EXEC_LO, EXEC_LO, 12),
    ];
    ro_words.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, false, true, true));
    ro_words.push(S_ENDPGM);
    let ro_prog = build(&ro_words, false);
    let ro_mod = emit_fragment_root(&ro_prog, &no_io(), &root, &bindings).expect("ro loads in wqm");
    dump_module("fs_wqm_ro_loads", &ro_mod.words);
}

#[test]
fn interp_and_stage_validation_refuses_mismatches() {
    let root = RootBlock::layout(&[], false).expect("empty root");

    let fs_err =
        |words: &[u32], io: &Io| match emit_fragment_root(&build(words, false), io, &root, &[]) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            other => panic!("expected Unsupported, got {other:?}"),
        };

    // Unpaired p1 (used in ALU without p2: v_add_f32 v2, v2, v2)
    let unpaired_p1 = build(&[vintrp(0, 2, 0, 0, 0), 0x0604_0502, S_ENDPGM], false);
    let p1_io = Io {
        inputs: vec![(
            input_of(&unpaired_p1, Reg::V(0)),
            Input::Barycentric {
                kind: Barycentric::PerspectiveCenter,
                index: 0,
            },
        )],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    assert_eq!(
        fs_err(&[vintrp(0, 2, 0, 0, 0), 0x0604_0502, S_ENDPGM], &p1_io),
        "unpaired interp p1"
    );

    // Unpaired p2 (no p1)
    let unpaired_p2 = build(&[vintrp(1, 2, 0, 0, 1), S_ENDPGM], false);
    let p2_io = Io {
        inputs: vec![(
            input_of(&unpaired_p2, Reg::V(1)),
            Input::Barycentric {
                kind: Barycentric::PerspectiveCenter,
                index: 1,
            },
        )],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    assert_eq!(
        fs_err(&[vintrp(1, 2, 0, 0, 1), S_ENDPGM], &p2_io),
        "unpaired interp p2"
    );

    // Attribute mismatch between p1 and p2
    let mismatch_words = [vintrp(0, 2, 0, 0, 0), vintrp(1, 2, 0, 1, 1), S_ENDPGM];
    let mismatch_prog = build(&mismatch_words, false);
    let pair_io = Io {
        inputs: vec![
            (
                input_of(&mismatch_prog, Reg::V(0)),
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 0,
                },
            ),
            (
                input_of(&mismatch_prog, Reg::V(1)),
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
    assert_eq!(
        fs_err(&mismatch_words, &pair_io),
        "interp attribute mismatch"
    );

    // Barycentric mismatch between p1 and p2
    let bary_words = [vintrp(0, 2, 0, 0, 0), vintrp(1, 2, 0, 0, 3), S_ENDPGM];
    let bary_prog = build(&bary_words, false);
    let bary_io = Io {
        inputs: vec![
            (
                input_of(&bary_prog, Reg::V(0)),
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 0,
                },
            ),
            (
                input_of(&bary_prog, Reg::V(3)),
                Input::Barycentric {
                    kind: Barycentric::LinearCenter,
                    index: 1,
                },
            ),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    assert_eq!(fs_err(&bary_words, &bary_io), "interp barycentric mismatch");

    // Conflicting interpolation modes on same attribute location
    let conflict_words = [
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vintrp(2, 3, 0, 1, 2),
        S_ENDPGM,
    ];
    let conflict_prog = build(&conflict_words, false);
    let conflict_io = Io {
        inputs: vec![
            (
                input_of(&conflict_prog, Reg::V(0)),
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 0,
                },
            ),
            (
                input_of(&conflict_prog, Reg::V(1)),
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
    assert_eq!(
        fs_err(&conflict_words, &conflict_io),
        "conflicting interpolation mode"
    );

    // Non-p0 vertex in v_interp_mov_f32
    assert_eq!(
        fs_err(&[vintrp(2, 2, 0, 0, 0), S_ENDPGM], &no_io()),
        "interp mov vertex"
    );

    // Mismatched EXEC across v_interp_p1_f32 -> restore -> v_interp_p2_f32 -> refused
    let exec_mismatch_words = [
        sop1(0x04, 12, EXEC_LO), // s_mov_b64 s[12:13], exec
        0x7E04_02F2,             // v_mov_b32 v2, 1.0
        vopc(0x11, 240, 2),      // v_cmpx_lt_f32 0.5, v2
        vintrp(0, 8, 0, 0, 0),   // v_interp_p1_f32 v8, v0, attr0.x (narrow EXEC)
        sop1(0x04, EXEC_LO, 12), // s_mov_b64 exec, s[12:13] (restored EXEC)
        vintrp(1, 8, 0, 0, 1),   // v_interp_p2_f32 v8, v1, attr0.x
        S_ENDPGM,
    ];
    let em_prog = build(&exec_mismatch_words, false);
    let em_io = Io {
        inputs: vec![
            (
                input_of(&em_prog, Reg::V(0)),
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 0,
                },
            ),
            (
                input_of(&em_prog, Reg::V(1)),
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
    assert_eq!(
        fs_err(&exec_mismatch_words, &em_io),
        "interp pair exec mismatch"
    );

    // Mixed Phi referencing v_interp_p1_f32 under uniform control flow (uses_exec == false) -> refused
    let mixed_words = [
        0xBF06_8000,           // s_cmp_eq_u32 s0, 0
        0xBF84_0002,           // s_cbranch_scc0 +2 -> B2 (word 4)
        vintrp(0, 8, 0, 0, 0), // v_interp_p1_f32 v8, v0, attr0.x
        0xBF82_0001,           // s_branch +1 -> B3 (word 5)
        0x7E10_02F2,           // v_mov_b32 v8, 1.0
        0x0610_10F2,           // v_add_f32 v8, 1.0, v8
        exp_inst(0, 0xF, 8, 8, 8, 8, false, true, true)[0],
        exp_inst(0, 0xF, 8, 8, 8, 8, false, true, true)[1],
        S_ENDPGM,
    ];
    let mixed_prog = build(&mixed_words, false);
    let mixed_io = Io {
        inputs: vec![(
            input_of(&mixed_prog, Reg::V(0)),
            Input::Barycentric {
                kind: Barycentric::PerspectiveCenter,
                index: 0,
            },
        )],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let s0_root = RootBlock::layout(&[RootShape::Constants(1)], false).expect("root");
    let err = emit_fragment_root(
        &mixed_prog,
        &mixed_io,
        &s0_root,
        &[(0, SgprBinding::Constant { field: 0, dword: 0 })],
    )
    .unwrap_err();
    match err {
        ShaderError::Unsupported { what, .. } => assert_eq!(what, "unpaired interp p1"),
        other => panic!("expected Unsupported(unpaired interp p1), got {other:?}"),
    }
}

#[test]
fn exec_phi_retraction_does_not_leave_stale_wqm_sgpr_mask() {
    // B0 -> B1 (loop header: s[12:13] = exec, uniform branch) -> B2 (v_cmpx_lt_f32) / B3 ->
    // B4 (join + loop latch back to B1) -> B5 (s_mov exec, s[12:13]; s_wqm s[16:17], exec; exp done).
    let mut words = vec![
        sop1(0x03, 4, 0x80),     // 0: s_mov_b32 s4, 0
        0x7E0C_02F2,             // 1: v_mov_b32 v6, 1.0
        sop1(0x04, 12, EXEC_LO), // 2 (B1 loop hdr): s_mov_b64 s[12:13], exec
        0xBF0A_8204,             // 3: s_cmp_lt_u32 s4, 2
        0xBF84_0007,             // 4: s_cbranch_scc0 +7 -> 12 (exit)
        0xBF06_8004,             // 5 (B2 if): s_cmp_eq_u32 s4, 0
        0xBF84_0002,             // 6: s_cbranch_scc0 +2 -> 9 (else)
        vopc(0x11, 240, 6),      // 7 (B3 then): v_cmpx_lt_f32 0.5, v6
        0xBF82_0001,             // 8: s_branch +1 -> 10 (join)
        0xBF80_0000,             // 9 (B4 else): s_nop 0
        sop2(0x00, 4, 4, 0x81),  // 10 (B4 join/latch): s_add_u32 s4, s4, 1
        0xBF82_FFF6,             // 11: s_branch -10 -> 2 (loop hdr)
        sop1(0x04, EXEC_LO, 12), // 12 (B5 exit): s_mov_b64 exec, s[12:13]
        sop1(0x0A, 16, EXEC_LO), // 13: s_wqm_b64 s[16:17], exec
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, 6, 6, 6, 6, false, true, true));
    words.push(S_ENDPGM);
    let root = RootBlock::layout(&[], false).expect("empty root");
    let module = emit_fragment_root(&build(&words, false), &no_io(), &root, &[]).expect("emit");
    dump_module("fs_wqm_phi_retraction", &module.words);
    let ops = opcodes(&module.words);
    assert!(
        ops.contains(&OP_GROUP_NON_UNIFORM_QUAD_SWAP),
        "retracted EXEC phi must not leave stale SGPR mask in WQM all_active"
    );
    assert!(
        ops.contains(&5380),
        "OpDemoteToHelperInvocation must be emitted for retracted EXEC phi mask"
    );
}

#[test]
fn compressed_empty_export_succeeds_without_v2float_panic() {
    let mut words = exp_inst(0, 0x0, 0, 0, 0, 0, true, true, true).to_vec();
    words.push(S_ENDPGM);
    let root = RootBlock::layout(&[], false).expect("empty root");
    let module = emit_fragment_root(&build(&words, false), &no_io(), &root, &[]).expect("emit");
    dump_module("fs_exp_compr_empty", &module.words);
}

#[test]
fn v_interp_p1_under_narrowed_exec_preserves_inactive_lanes() {
    // Initialize v2 = 1.0, save EXEC, narrow EXEC via v_cmpx_lt_f32 0.5, v6 (v6 = FragCoord.x),
    // interpolate attr0.x into v2 across p1+p2, restore EXEC, and export mrt0 = v2.
    let mut words = vec![
        0x7E04_02F2,             // v_mov_b32 v2, 1.0
        sop1(0x04, 12, EXEC_LO), // s_mov_b64 s[12:13], exec
        vopc(0x11, 240, 6),      // v_cmpx_lt_f32 0.5, v6
        vintrp(0, 2, 0, 0, 0),   // v_interp_p1_f32 v2, v0, attr0.x
        vintrp(1, 2, 0, 0, 1),   // v_interp_p2_f32 v2, v1, attr0.x
        sop1(0x04, EXEC_LO, 12), // s_mov_b64 exec, s[12:13]
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, 2, 2, 2, 2, false, true, true));
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let io = Io {
        inputs: vec![
            (
                input_of(&program, Reg::V(0)),
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 0,
                },
            ),
            (
                input_of(&program, Reg::V(1)),
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 1,
                },
            ),
            (input_of(&program, Reg::V(6)), Input::Position(0)),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[], false).expect("empty root");
    let module = emit_fragment_root(&program, &io, &root, &[]).expect("emit");
    dump_module("fs_interp_p1_narrow_exec", &module.words);

    let mut mem = std::collections::BTreeMap::new();
    let active = eval_spirv_stage(
        &module.words,
        &[],
        &mut mem,
        &[
            (11, 15, [0.75f32.to_bits(), 0, 0, 0]),
            (30, 0, [3.5f32.to_bits(), 0, 0, 0]),
        ],
    );
    assert_eq!(active[&(30, 0)], vec![3.5f32.to_bits(); 4]);

    let inactive = eval_spirv_stage(
        &module.words,
        &[],
        &mut mem,
        &[
            (11, 15, [0.25f32.to_bits(), 0, 0, 0]),
            (30, 0, [3.5f32.to_bits(), 0, 0, 0]),
        ],
    );
    assert_eq!(inactive[&(30, 0)], vec![1.0f32.to_bits(); 4]);
}

#[test]
fn overwritten_barycentric_vgpr_under_exec_emits_undef_and_computes_values() {
    // Fragment shader with uses_exec == true:
    //   v_interp_p1_f32 v2, v0, attr0.x
    //   v_interp_p2_f32 v2, v1, attr0.x
    //   v_mov_b32 v0, 0.5                 ; overwrites barycentric v0 under all-active EXEC
    //   s_mov_b64 s[12:13], exec
    //   v_cmpx_lt_f32 0.5, v2             ; narrows EXEC to lanes with attr0.x > 0.5
    //   v_add_f32 v0, 1.0, v0             ; v0 = 1.5 where active, 0.5 otherwise
    //   s_mov_b64 exec, s[12:13]
    //   s_and_b64 exec, exec, s[12:13]
    //   exp mrt0 v0, v2, v0, v2 done vm
    //   s_endpgm
    let mut words = vec![
        vintrp(0, 2, 0, 0, 0),            // v_interp_p1_f32 v2, v0, attr0.x
        vintrp(1, 2, 0, 0, 1),            // v_interp_p2_f32 v2, v1, attr0.x
        vop1(0x01, 0, 240),               // v_mov_b32 v0, 0.5
        sop1(0x04, 12, EXEC_LO),          // s_mov_b64 s[12:13], exec
        vopc(0x11, 240, 2),               // v_cmpx_lt_f32 0.5, v2
        0x0600_00F2,                      // v_add_f32 v0, 1.0, v0
        sop1(0x04, EXEC_LO, 12),          // s_mov_b64 exec, s[12:13]
        sop2(0x0F, EXEC_LO, EXEC_LO, 12), // s_and_b64 exec, exec, s[12:13]
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, 0, 2, 0, 2, false, true, true));
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let io = Io {
        inputs: vec![
            (
                input_of(&program, Reg::V(0)),
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 0,
                },
            ),
            (
                input_of(&program, Reg::V(1)),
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
    let root = RootBlock::layout(&[], false).expect("empty root");
    let module = emit_fragment_root(&program, &io, &root, &[]).expect("emit");
    dump_module("fs_barycentric_scratch_overwrite", &module.words);

    let mut mem = std::collections::BTreeMap::new();
    let taken = eval_spirv_stage(
        &module.words,
        &[],
        &mut mem,
        &[(30, 0, [0.75f32.to_bits(), 0, 0, 0])],
    );
    assert_eq!(
        taken[&(30, 0)],
        vec![
            1.5f32.to_bits(),
            0.75f32.to_bits(),
            1.5f32.to_bits(),
            0.75f32.to_bits(),
        ]
    );

    let skipped = eval_spirv_stage(
        &module.words,
        &[],
        &mut mem,
        &[(30, 0, [0.25f32.to_bits(), 0, 0, 0])],
    );
    assert_eq!(
        skipped[&(30, 0)],
        vec![
            0.5f32.to_bits(),
            0.25f32.to_bits(),
            0.5f32.to_bits(),
            0.25f32.to_bits(),
        ]
    );

    // Also verify interpolating directly into v0 under uses_exec == true works end-to-end.
    let mut into_v0 = vec![
        vintrp(0, 0, 0, 0, 0),            // v_interp_p1_f32 v0, v0, attr0.x
        vintrp(1, 0, 0, 0, 1),            // v_interp_p2_f32 v0, v1, attr0.x
        sop1(0x04, 12, EXEC_LO),          // s_mov_b64 s[12:13], exec
        vopc(0x11, 240, 0),               // v_cmpx_lt_f32 0.5, v0
        0x0600_00F2,                      // v_add_f32 v0, 1.0, v0
        sop1(0x04, EXEC_LO, 12),          // s_mov_b64 exec, s[12:13]
        sop2(0x0F, EXEC_LO, EXEC_LO, 12), // s_and_b64 exec, exec, s[12:13]
    ];
    into_v0.extend_from_slice(&exp_inst(0, 0xF, 0, 0, 0, 0, false, true, true));
    into_v0.push(S_ENDPGM);
    let into_prog = build(&into_v0, false);
    let into_io = Io {
        inputs: vec![
            (
                input_of(&into_prog, Reg::V(0)),
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 0,
                },
            ),
            (
                input_of(&into_prog, Reg::V(1)),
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
    let into_mod = emit_fragment_root(&into_prog, &into_io, &root, &[]).expect("interp into v0");
    dump_module("fs_interp_into_barycentric_v0", &into_mod.words);
    let into_out = eval_spirv_stage(
        &into_mod.words,
        &[],
        &mut mem,
        &[(30, 0, [0.75f32.to_bits(), 0, 0, 0])],
    );
    assert_eq!(into_out[&(30, 0)], vec![1.75f32.to_bits(); 4]);
}

#[test]
fn raw_barycentric_data_reads_and_partial_overwrites_are_refused() {
    let root = RootBlock::layout(&[], false).expect("empty root");
    let bary0_io = |prog: &Program| Io {
        inputs: vec![(
            input_of(prog, Reg::V(0)),
            Input::Barycentric {
                kind: Barycentric::PerspectiveCenter,
                index: 0,
            },
        )],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let fs_bary_err = |words: &[u32], with_v1: bool| {
        let prog = build(words, false);
        let mut io = bary0_io(&prog);
        if with_v1 {
            io.inputs.push((
                input_of(&prog, Reg::V(1)),
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 1,
                },
            ));
        }
        match emit_fragment_root(&prog, &io, &root, &[]) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            other => panic!("expected Unsupported, got {other:?}"),
        }
    };

    // 1. Direct non-v_interp data read without EXEC modeling (v_add_f32 v2, 1.0, v0).
    let mut direct_no_exec = vec![0x0604_00F2];
    direct_no_exec.extend_from_slice(&exp_inst(0, 0xF, 2, 2, 2, 2, false, true, true));
    direct_no_exec.push(S_ENDPGM);
    assert_eq!(fs_bary_err(&direct_no_exec, false), "raw barycentric read");

    // 2. Direct non-v_interp data read with EXEC modeling (uses_exec == true).
    let mut direct_with_exec = vec![0x0604_00F2, vopc(0x11, 240, 2)];
    direct_with_exec.extend_from_slice(&exp_inst(0, 0xF, 2, 2, 2, 2, false, true, true));
    direct_with_exec.push(S_ENDPGM);
    assert_eq!(
        fs_bary_err(&direct_with_exec, false),
        "raw barycentric read"
    );

    // 3. Accumulating into barycentric v0 (v_fmac_f32 v0, 1.0, v2) reads raw v0.
    let mut fmac_into_v0 = vec![
        vintrp(0, 2, 0, 0, 0), // v_interp_p1_f32 v2, v0, attr0.x
        vintrp(1, 2, 0, 0, 1), // v_interp_p2_f32 v2, v1, attr0.x
        0x5600_04F2,           // v_fmac_f32 v0, 1.0, v2
        vopc(0x11, 240, 0),    // v_cmpx_lt_f32 0.5, v0
    ];
    fmac_into_v0.extend_from_slice(&exp_inst(0, 0xF, 0, 0, 0, 0, false, true, true));
    fmac_into_v0.push(S_ENDPGM);
    assert_eq!(fs_bary_err(&fmac_into_v0, true), "raw barycentric read");

    // 3b. The other accumulators read their destination too: v_dot4c_i32_i8 and v_fmac_f16
    //     v0, v2, v2, with the export of v2 under narrowed EXEC.
    for accumulate in [0x1A00_0502, 0x6C00_0502] {
        let mut into_v0 = vec![
            vintrp(0, 2, 0, 0, 0), // v_interp_p1_f32 v2, v0, attr0.x
            vintrp(1, 2, 0, 0, 1), // v_interp_p2_f32 v2, v1, attr0.x
            accumulate,
            vopc(0x11, 240, 2), // v_cmpx_lt_f32 0.5, v2
        ];
        into_v0.extend_from_slice(&exp_inst(0, 0xF, 2, 2, 2, 2, false, true, true));
        into_v0.push(S_ENDPGM);
        assert_eq!(fs_bary_err(&into_v0, true), "raw barycentric read");
    }

    // 4. Overwriting v0 under narrowed EXEC, restoring EXEC, then reading v0 leaks OpUndef -> refused.
    let mut narrow_overwrite = vec![
        vintrp(0, 2, 0, 0, 0),   // v_interp_p1_f32 v2, v0, attr0.x
        vintrp(1, 2, 0, 0, 1),   // v_interp_p2_f32 v2, v1, attr0.x
        sop1(0x04, 12, EXEC_LO), // s_mov_b64 s[12:13], exec
        vopc(0x11, 240, 2),      // v_cmpx_lt_f32 0.5, v2
        vop1(0x01, 0, 240),      // v_mov_b32 v0, 0.5 (under narrowed EXEC!)
        sop1(0x04, EXEC_LO, 12), // s_mov_b64 exec, s[12:13]
    ];
    narrow_overwrite.extend_from_slice(&exp_inst(0, 0xF, 0, 2, 2, 2, false, true, true));
    narrow_overwrite.push(S_ENDPGM);
    assert_eq!(fs_bary_err(&narrow_overwrite, true), "raw barycentric read");

    // 5. Overwriting v0 in only one branch arm and reading the join phi -> refused.
    let s0_root = RootBlock::layout(&[RootShape::Constants(1)], false).expect("root");
    let branch_partial = [
        0xBF06_8000, // s_cmp_eq_u32 s0, 0
        0xBF84_0001, // s_cbranch_scc0 +1 -> word 3
        vop1(0x01, 0, 240),
        exp_inst(0, 0xF, 0, 0, 0, 0, false, true, true)[0],
        exp_inst(0, 0xF, 0, 0, 0, 0, false, true, true)[1],
        S_ENDPGM,
    ];
    let bp_prog = build(&branch_partial, false);
    match emit_fragment_root(
        &bp_prog,
        &bary0_io(&bp_prog),
        &s0_root,
        &[(0, SgprBinding::Constant { field: 0, dword: 0 })],
    ) {
        Err(ShaderError::Unsupported { what, .. }) => assert_eq!(what, "raw barycentric read"),
        other => panic!("expected Unsupported(raw barycentric read), got {other:?}"),
    }

    // 6. Overwriting v0 BEFORE v_interp_p1_f32 reads v0 -> refused as invalid barycentric.
    let mut overwrite_before_interp = vec![
        vop1(0x01, 0, 240),    // v_mov_b32 v0, 0.5
        vintrp(0, 2, 0, 0, 0), // v_interp_p1_f32 v2, v0, attr0.x
        vintrp(1, 2, 0, 0, 1), // v_interp_p2_f32 v2, v1, attr0.x
    ];
    overwrite_before_interp.extend_from_slice(&exp_inst(0, 0xF, 2, 2, 2, 2, false, true, true));
    overwrite_before_interp.push(S_ENDPGM);
    let obi_prog = build(&overwrite_before_interp, false);
    let obi_io = Io {
        inputs: vec![(
            input_of(&obi_prog, Reg::V(1)),
            Input::Barycentric {
                kind: Barycentric::PerspectiveCenter,
                index: 1,
            },
        )],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    match emit_fragment_root(&obi_prog, &obi_io, &root, &[]) {
        Err(ShaderError::Unsupported { what, .. }) => assert_eq!(what, "interp p1 barycentric"),
        other => panic!("expected Unsupported(interp p1 barycentric), got {other:?}"),
    }
}

/// The words of `bin/gfxstage.rs`'s `--nest-exit` section (duplicated
/// there): the pixel form of `spirv/tests/cfg.rs`'s virtual-exit
/// program. Block 0 branches to the jump arm (which sets `v0 = 0.0`
/// and reaches the shared end) or to block 1, whose other successor
/// is the own end; the loop in between exits to the shared end.
/// Shared exports `mrt0 v0` done; Own narrows EXEC to nothing
/// (`v_cmpx_gt_f32 0.5, v0` is false with `v0 = 1.0`) and discards
/// with `exp null ... done`.
fn virtual_exit_pixel_words() -> Vec<u32> {
    let mut words = vec![
        vop1(0x01, 0, 242),    // 0: v_mov_b32 v0, 1.0
        0xBE84_0380,           // 1: s_mov_b32 s4, 0
        0xBF06_8000,           // 2: B0: s_cmp_eq_u32 s0, 0
        0xBF85_0006,           // 3: s_cbranch_scc1 -> B5 (10)
        0xBF06_8001,           // 4: P: s_cmp_eq_u32 s1, 0
        0xBF85_0009,           // 5: s_cbranch_scc1 -> Own (15)
        0x8004_8104,           // 6: LH: s_add_u32 s4, s4, 1
        0xBF06_8304,           // 7: s_cmp_eq_u32 s4, 3
        0xBF85_0003,           // 8: s_cbranch_scc1 -> Shared (12)
        0xBF82_FFFC,           // 9: latch: s_branch -> LH (6)
        vop1(0x01, 0, 128),    // 10: B5: v_mov_b32 v0, 0.0
        0xBF82_0000,           // 11: s_branch -> Shared (12)
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, 0, 0, 0, 0, false, true, false)); // 12: Shared
    words.push(S_ENDPGM); // 14
    words.push(vopc(0x14, 240, 0)); // 15: Own: v_cmpx_gt_f32 0.5, v0 (false: EXEC empties)
    words.extend_from_slice(&exp_inst(9, 0, 0, 0, 0, 0, false, true, false)); // 16: exp null done
    words.push(S_ENDPGM); // 18
    words
}

#[test]
fn a_pixel_selection_whose_merge_is_the_virtual_exit_keeps_discard_and_export_exact() {
    // The structural invariant (#369): the shared end's export runs
    // in the shared block and is followed only by the branch to the
    // returning synthetic merge, and the own end's discard is
    // followed only by its own return (it sits in block 1's arm, so
    // it may not branch to the outer merge). Nothing runs after the
    // demote or after the done export on either path. The values on
    // the export paths are asserted on the stage interpreter; the
    // discard path's value (the cleared target survives) is asserted
    // on device by `gfxstage --nest-exit`.
    let program = build(&virtual_exit_pixel_words(), false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let at = |offset: usize| {
        program
            .blocks
            .iter()
            .position(|block| block.offset == offset)
            .expect("a block offset")
    };
    let merge = plan
        .merges
        .iter()
        .find(|merge| merge.selection_x && merge.to_return)
        .expect("a returning synthetic selection merge");
    assert_eq!(merge.from_blocks, [at(48)], "Shared only");
    assert_eq!(plan.return_merge(at(48)), Some(merge.node));
    assert_eq!(plan.return_merge(at(60)), None, "Own keeps its return");

    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    let module = emit_fragment_root(&program, &io, &root, &bindings).expect("emit fragment");
    dump_module("fs_virtual_exit_discard_export", &module.words);

    let insts = instructions(&module.words);
    assert!(
        insts.iter().any(|(op, _)| *op == 5380),
        "OpDemoteToHelperInvocation in the demote helper"
    );
    // In main the own end's discard is a call to that helper, and the
    // own block ends right after it with its return.
    let main = insts
        .iter()
        .rposition(|(op, _)| *op == OP_FUNCTION)
        .expect("main function");
    let call = insts[main..]
        .iter()
        .position(|(op, _)| *op == 57)
        .expect("the demote helper call in the own end");
    assert_eq!(
        insts[main + call + 1].0, OP_RETURN,
        "nothing runs after the discard but the own end's return"
    );
    let store = main
        + insts[main..]
            .iter()
            .position(|(op, _)| *op == OP_STORE)
            .expect("the shared end's export store");
    assert_eq!(
        insts[store + 1].0, OP_BRANCH,
        "nothing runs after the done export but the branch to the returning merge"
    );
    // That branch targets the returning merge itself: the label it
    // names heads a block whose only instruction is OpReturn.
    let target = insts[store + 1].1[0];
    let merge_at = main
        + insts[main..]
            .iter()
            .position(|(op, ops)| *op == OP_LABEL && ops.first() == Some(&target))
            .expect("the branch target label");
    assert_eq!(
        insts[merge_at + 1].0, OP_RETURN,
        "the branch targets the returning synthetic merge"
    );
    assert_eq!(
        insts[merge_at + 2].0, OP_FUNCTION_END,
        "the returning merge contains nothing else"
    );

    let mut mem = std::collections::BTreeMap::new();
    let via_jump_arm = eval_spirv_stage(&module.words, &[0, 0], &mut mem, &[]);
    assert_eq!(
        via_jump_arm[&(30, 0)],
        vec![0; 4],
        "B5 arm exports 0.0 from the shared end"
    );
    let via_loop = eval_spirv_stage(&module.words, &[1, 1], &mut mem, &[]);
    assert_eq!(
        via_loop[&(30, 0)],
        vec![1.0f32.to_bits(); 4],
        "loop exit exports 1.0 from the shared end"
    );
}

#[test]
fn fragment_separated_early_returns_sharing_bare_end_keep_discard_and_export_exact() {
    let mut words = vec![
        vop1(0x01, 0, 242), //  0: v_mov_b32 v0, 1.0
        0xBE84_0380,        //  1: s_mov_b32 s4, 0
        0xBF06_8000,        //  2: P: s_cmp_eq_u32 s0, 0
        0xBF85_0005,        //  3: s_cbranch_scc1 -> SynthHdr (9)
        0xBF06_8001,        //  4: L1_a: s_cmp_eq_u32 s1, 0
        0xBF85_0019,        //  5: s_cbranch_scc1 -> L1_disc (31)
        vop1(0x01, 0, 128), //  6: L1_b: v_mov_b32 v0, 0.0
        0xBF06_8100,        //  7: s_cmp_eq_u32 s0, 1
        0xBF85_001A,        //  8: s_cbranch_scc1 -> E_ret (35)
        0x8004_8104,        //  9: SynthHdr: s_add_u32 s4, s4, 1
        0xBF07_8204,        // 10: s_cmp_lg_u32 s4, 2
        0xBF85_0002,        // 11: s_cbranch_scc1 -> Latch (14)
        0x8004_8004,        // 12: ExitA: s_add_u32 s4, s4, 0 (non-empty exit block)
        0xBF82_0005,        // 13: s_branch -> L2_a (19)
        0xBF06_8200,        // 14: Latch: s_cmp_eq_u32 s0, 2
        0xBF85_0001,        // 15: s_cbranch_scc1 -> ExitB (17)
        0xBF82_FFF8,        // 16: Back: s_branch -> SynthHdr (9)
        0x8004_8004,        // 17: ExitB: s_add_u32 s4, s4, 0 (non-empty exit block)
        0xBF82_0000,        // 18: s_branch -> L2_a (19)
        0xBF06_8101,        // 19: L2_a: s_cmp_eq_u32 s1, 1
        0xBF85_000E,        // 20: s_cbranch_scc1 -> E_ret (35)
        0xBF06_8200,        // 21: L2_b: s_cmp_eq_u32 s0, 2
        0xBF85_000C,        // 22: s_cbranch_scc1 -> E_ret (35)
        0xBF06_8301,        // 23: M_end: s_cmp_eq_u32 s1, 3
        0xBF85_0002,        // 24: s_cbranch_scc1 -> ArmA (27)
        vop1(0x01, 0, 240), // 25: ArmB: v_mov_b32 v0, 0.5
        0xBF82_0001,        // 26: s_branch -> End2 (28)
        vop1(0x01, 0, 244), // 27: ArmA: v_mov_b32 v0, 2.0
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, 0, 0, 0, 0, false, true, false)); // 28: End2
    words.push(S_ENDPGM); // 30
    words.push(vopc(0x14, 240, 0)); // 31: L1_disc: v_cmpx_gt_f32 0.5, v0
    words.extend_from_slice(&exp_inst(9, 0, 0, 0, 0, 0, false, true, false)); // 32: exp null done
    words.push(0xBF82_0000); // 34: s_branch -> E_ret (35)
    words.push(S_ENDPGM); // 35: E_ret (shared bare s_endpgm)

    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("fragment shared bare end");
    let e_ret = program
        .blocks
        .iter()
        .position(|b| b.offset == 35 * 4)
        .expect("E_ret block");
    assert_eq!(plan.in_ladder[e_ret], None);
    assert!(
        plan.ladders
            .iter()
            .filter(|l| l.steps.contains(&crate::cfg::LadderStep::Return(e_ret)))
            .count()
            == 2
    );
    assert!(!plan.nodes.contains(&crate::cfg::Node::Block(e_ret)));

    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    let module = emit_fragment_root(&program, &io, &root, &bindings).expect("emit fragment");
    dump_module("fs_separated_early_return_bare_end", &module.words);

    let insts = instructions(&module.words);
    assert!(
        insts.iter().any(|(op, _)| *op == 5380),
        "OpDemoteToHelperInvocation in the demote helper"
    );
    assert!(
        insts.iter().any(|(op, _)| *op == OP_STORE),
        "export store emitted on the continuing path"
    );

    let mut mem = std::collections::BTreeMap::new();
    let arm_b = eval_spirv_stage(&module.words, &[0, 0], &mut mem, &[]);
    assert_eq!(arm_b[&(30, 0)], vec![0.5f32.to_bits(); 4]);
    let arm_a = eval_spirv_stage(&module.words, &[0, 3], &mut mem, &[]);
    assert_eq!(arm_a[&(30, 0)], vec![2.0f32.to_bits(); 4]);
}

#[test]
fn a_fragment_read_of_an_undeclared_input_vgpr_is_refused() {
    // #351: v_add_f32 v3, 1.0, v2 ; exp mrt0 v3, v3, v3, v3 (done).
    // v2 is a program input the fragment stage does not define unless the
    // caller declares it, so the read is refused by name at offset 0.
    let root = RootBlock::layout(&[], false).expect("empty root");
    let mut words = vec![0x0606_04F2];
    words.extend_from_slice(&exp_inst(0, 0xF, 3, 3, 3, 3, false, true, true));
    words.push(S_ENDPGM);
    let program = build(&words, false);
    assert_eq!(program.blocks[0].insts[0].name(), "v_add_f32");
    let empty_io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let widths = ParamWidths::default().with_hardware_vgprs(4);
    match emit_fragment_root_with(&program, &empty_io, &root, &[], &widths) {
        Err(ShaderError::Unsupported { offset, what }) => {
            assert_eq!((offset, what), (0, "undefined input register"));
        }
        other => panic!("expected Unsupported(undefined input register), got {other:?}"),
    }

    // Declaring v2 as the position's z channel defines it: the emitted
    // module adds 1.0 to FragCoord.z (2.0 here) and exports 3.0.
    let declared_io = Io {
        inputs: vec![(input_of(&program, Reg::V(2)), Input::Position(2))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module =
        emit_fragment_root_with(&program, &declared_io, &root, &[], &widths).expect("declared v2");
    dump_module("fs_undefined_input_declared", &module.words);
    let mut mem = std::collections::BTreeMap::new();
    let outs = eval_spirv_stage(
        &module.words,
        &[],
        &mut mem,
        &[(11, 15, [0, 0, 2.0f32.to_bits(), 0])],
    );
    assert_eq!(outs[&(30, 0)], vec![3.0f32.to_bits(); 4]);

    // A full overwrite of v2 before the read is not a read of the input:
    // v_mov_b32 v2, 0.5 ; v_add_f32 v3, 1.0, v2 ; exp mrt0 ... emits with
    // no declaration and exports 1.5.
    let mut overwritten = vec![vop1(0x01, 2, 240), 0x0606_04F2];
    overwritten.extend_from_slice(&exp_inst(0, 0xF, 3, 3, 3, 3, false, true, true));
    overwritten.push(S_ENDPGM);
    let program = build(&overwritten, false);
    let module = emit_fragment_root_with(&program, &empty_io, &root, &[], &widths)
        .expect("v2 overwritten first");
    dump_module("fs_undefined_input_overwritten", &module.words);
    let outs = eval_spirv_stage(&module.words, &[], &mut mem, &[]);
    assert_eq!(outs[&(30, 0)], vec![1.5f32.to_bits(); 4]);
}
#[test]
fn a_vertex_read_of_an_undeclared_input_vgpr_is_refused() {
    // #351: v_add_nc_u32 v3, 1, v1 ; exp pos0 v3, v3, v3, v3 (done).
    // v1 is refused until the caller declares it the instance id.
    let root = RootBlock::layout(&[], false).expect("empty root");
    let mut words = vec![0x4A06_0281];
    words.extend_from_slice(&exp_inst(12, 0xF, 3, 3, 3, 3, false, true, false));
    words.push(S_ENDPGM);
    let program = build(&words, false);
    assert_eq!(program.blocks[0].insts[0].name(), "v_add_nc_u32");
    let empty_io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let widths = ParamWidths::default().with_hardware_vgprs(2);
    match emit_vertex_root_with(
        &program,
        &empty_io,
        &root,
        &[],
        VertexOptions::default(),
        &widths,
    ) {
        Err(ShaderError::Unsupported { offset, what }) => {
            assert_eq!((offset, what), (0, "undefined input register"));
        }
        other => panic!("expected Unsupported(undefined input register), got {other:?}"),
    }

    // Declared as the instance id, it translates: with instance index 7 the
    // position exported is the integer 8 (as f32 bits) in every component.
    let declared_io = Io {
        inputs: vec![(input_of(&program, Reg::V(1)), Input::InstanceId)],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_vertex_root_with(
        &program,
        &declared_io,
        &root,
        &[],
        VertexOptions::default(),
        &widths,
    )
    .expect("declared v1");
    dump_module("vs_undefined_input_declared", &module.words);
    let mut mem = std::collections::BTreeMap::new();
    let outs = eval_spirv_stage(&module.words, &[], &mut mem, &[(11, 43, [7, 0, 0, 0])]);
    assert_eq!(outs[&(11, 0)], vec![8; 4]);
}
#[test]
fn a_narrowed_exec_overwrite_of_an_undeclared_vgpr_is_refused_when_read() {
    // #351 round 1: s_mov_b64 s[12:13], exec ; v_cmpx_lt_f32 0.5, v3 ;
    // v_mov_b32 v2, 0.5 (under the narrowed EXEC) ; s_mov_b64 exec, s[12:13] ;
    // v_add_f32 v4, v2, 1.0 ; exp mrt0 v4, v4, v4, v4 (done).
    // Lanes outside the compare keep v2's undefined input value, so the read
    // of v2 is refused. v3 is declared (position y), v2 is not.
    let root = RootBlock::layout(&[], false).expect("empty root");
    let mut words = vec![
        sop1(0x04, 12, EXEC_LO),
        vopc(0x11, 240, 3),
        vop1(0x01, 2, 240),
        sop1(0x04, EXEC_LO, 12),
        0x0608_04F2, // v_add_f32 v4, 1.0, v2
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, 4, 4, 4, 4, false, true, true));
    words.push(S_ENDPGM);
    let program = build(&words, false);
    assert_eq!(program.blocks[0].insts[4].name(), "v_add_f32");
    let io = Io {
        inputs: vec![(input_of(&program, Reg::V(3)), Input::Position(1))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let widths = ParamWidths::default().with_hardware_vgprs(4);
    match emit_fragment_root_with(&program, &io, &root, &[], &widths) {
        Err(ShaderError::Unsupported { offset, what }) => {
            assert_eq!((offset, what), (16, "undefined input register"));
        }
        other => panic!("expected Unsupported(undefined input register), got {other:?}"),
    }

    // The same overwrite under all-active EXEC (entry mask, saved and
    // restored around it) translates and exports 1.5.
    let mut words = vec![
        sop1(0x04, 12, EXEC_LO),
        vop1(0x01, 2, 240),
        sop1(0x04, EXEC_LO, 12),
        0x0608_04F2,
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, 4, 4, 4, 4, false, true, true));
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let empty_io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_fragment_root_with(&program, &empty_io, &root, &[], &widths)
        .expect("all-active overwrite");
    dump_module("fs_undefined_input_all_active", &module.words);
    let mut mem = std::collections::BTreeMap::new();
    let outs = eval_spirv_stage(&module.words, &[], &mut mem, &[]);
    assert_eq!(outs[&(30, 0)], vec![1.5f32.to_bits(); 4]);
}
#[test]
fn an_or_restored_exec_overwrite_of_an_undeclared_vgpr_translates() {
    // #351 Codex round 3: v_cmp_gt_u32 vcc, 8, v3 ;
    // s_and_saveexec_b64 s[12:13], vcc ; v_cmpx_lt_f32 0.5, v3 ;
    // v_mov_b32 v2, 0.5 (narrowed) ; s_or_b64 exec, exec, s[12:13] ;
    // v_mov_b32 v2, 0.5 (restored all-active) ; v_add_f32 v4, 1.0, v2 ;
    // exp mrt0 v4, v4, v4, v4 (done). The OR restores the entry mask the
    // saveexec saved, so the second overwrite is clean.
    let root = RootBlock::layout(&[], false).expect("empty root");
    let mut words = vec![
        vopc(0xC4, 136, 3), // v_cmp_gt_u32 vcc, 8, v3
        0xBE8C_246A,        // s_and_saveexec_b64 s[12:13], vcc
        vopc(0x11, 240, 3),
        vop1(0x01, 2, 240),
        sop2(0x11, EXEC_LO, EXEC_LO, 12), // s_or_b64 exec, exec, s[12:13]
        vop1(0x01, 2, 240),
        0x0608_04F2,
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, 4, 4, 4, 4, false, true, true));
    words.push(S_ENDPGM);
    let program = build(&words, false);
    assert_eq!(program.blocks[0].insts[0].name(), "v_cmp_gt_u32");
    let io = Io {
        inputs: vec![(input_of(&program, Reg::V(3)), Input::Position(1))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let widths = ParamWidths::default().with_hardware_vgprs(4);
    let module = emit_fragment_root_with(&program, &io, &root, &[], &widths)
        .expect("or-restored exec overwrite is clean");
    dump_module("fs_undefined_input_or_restore", &module.words);
    let mut mem = std::collections::BTreeMap::new();
    let outs = eval_spirv_stage(&module.words, &[], &mut mem, &[]);
    assert_eq!(outs[&(30, 0)], vec![1.5f32.to_bits(); 4]);
}
#[test]
fn a_dpp_masked_overwrite_of_an_undeclared_vgpr_is_refused_when_read() {
    // v_mov_b32_dpp v2, v3 row_shr:1 row_mask:0xD bound_ctrl:1 ;
    // v_add_f32 v4, 1.0, v2 ; exp mrt0 v4, v4, v4, v4 (done).
    // Rows outside the destination mask keep v2's undefined input value.
    let root = RootBlock::layout(&[], false).expect("empty root");
    let mut words = vec![
        0x7E04_02FA,
        dpp16_ext(0x111, 0xD, 0xF, true, false, 3),
        0x0608_04F2, // v_add_f32 v4, 1.0, v2
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, 4, 4, 4, 4, false, true, true));
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let io = Io {
        inputs: vec![(input_of(&program, Reg::V(3)), Input::Position(1))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let widths = ParamWidths::default().with_hardware_vgprs(4);
    match emit_fragment_root_with(&program, &io, &root, &[], &widths) {
        Err(ShaderError::Unsupported { offset, what }) => {
            assert_eq!((offset, what), (8, "undefined input register"));
        }
        other => panic!("expected Unsupported(undefined input register), got {other:?}"),
    }
}
#[test]
fn a_full_mask_dpp_overwrite_of_an_undeclared_vgpr_translates() {
    // #351 Codex round 3: v_mov_b32 v3, 0.5 ;
    // v_mov_b32_dpp v2, v3 row_shr:1 row_mask:0xF bank_mask:0xF bound_ctrl:1 ;
    // exp mrt0 v2, v2, v2, v2 (done). Every lane is replaced (full masks,
    // bound_ctrl runs the base op with a zero source on a failed fetch), so
    // v2's undefined old value cannot reach the export. Lane 0's fetch
    // fails, so it exports 0.
    let root = RootBlock::layout(&[], false).expect("empty root");
    let mut words = vec![
        vop1(0x01, 3, 240),
        0x7E04_02FA,
        dpp16_ext(0x111, 0xF, 0xF, true, false, 3),
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, 2, 2, 2, 2, false, true, true));
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let empty_io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let widths = ParamWidths::default().with_hardware_vgprs(4);
    let module = emit_fragment_root_with(&program, &empty_io, &root, &[], &widths)
        .expect("full-mask DPP overwrites v2");
    dump_module("fs_undefined_input_dpp_full_mask", &module.words);
    let mut mem = std::collections::BTreeMap::new();
    let outs = eval_spirv_stage(&module.words, &[], &mut mem, &[]);
    assert_eq!(outs[&(30, 0)], vec![0; 4]);
}
#[test]
fn a_dpp8_overwrite_of_an_undeclared_vgpr_is_refused_when_read() {
    // #351 Codex round 3: v_mov_b32 v3, 0.5 ;
    // v_mov_b32_dpp8 v2, v3 (selectors of the DPP8 tests) ;
    // exp mrt0 v2, v2, v2, v2 (done). In a fragment (partial) wave a DPP8
    // fetch from a lane the subgroup does not hold keeps the old
    // destination, so v2's undefined input flows into the export.
    let root = RootBlock::layout(&[], false).expect("empty root");
    let mut words = vec![vop1(0x01, 3, 240), 0x7E04_02EA, 0x0539_77u32 << 8];
    words.extend_from_slice(&exp_inst(0, 0xF, 2, 2, 2, 2, false, true, true));
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let empty_io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let widths = ParamWidths::default().with_hardware_vgprs(3);
    match emit_fragment_root_with(&program, &empty_io, &root, &[], &widths) {
        Err(ShaderError::Unsupported { offset, what }) => {
            assert_eq!((offset, what), (4, "undefined input register"));
        }
        other => panic!("expected Unsupported(undefined input register), got {other:?}"),
    }
}
#[test]
fn a_masked_load_into_an_undeclared_vgpr_is_refused_when_read() {
    // s_mov_b64 s[12:13], exec ; v_cmpx_lt_f32 0.5, v3 ;
    // global_load_dword v2, v3, s[0:1] (under the narrowed EXEC) ;
    // s_mov_b64 exec, s[12:13] ; v_add_f32 v4, 1.0, v2 ; exp mrt0 v4 done.
    // Inactive lanes keep v2's undefined input value across the load.
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    let mut words = vec![
        sop1(0x04, 12, EXEC_LO),
        vopc(0x11, 240, 3),
        0xDC30_8000,
        0x0200_0003, // global_load_dword v2, v3, s[0:1]
        sop1(0x04, EXEC_LO, 12),
        0x0608_04F2, // v_add_f32 v4, 1.0, v2
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, 4, 4, 4, 4, false, true, true));
    words.push(S_ENDPGM);
    let program = build(&words, false);
    assert_eq!(program.blocks[0].insts[2].name(), "global_load_dword");
    assert!(program.blocks[0].insts[2].write(Reg::V(2)).is_some());
    let io = Io {
        inputs: vec![(input_of(&program, Reg::V(3)), Input::Position(1))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let widths = ParamWidths::default().with_hardware_vgprs(4);
    match emit_fragment_root_with(&program, &io, &root, &bindings, &widths) {
        Err(ShaderError::Unsupported { offset, what }) => {
            assert_eq!((offset, what), (20, "undefined input register"));
        }
        other => panic!("expected Unsupported(undefined input register), got {other:?}"),
    }
}
#[test]
fn a_packed_half_op_writing_both_halves_translates_on_an_undeclared_vgpr() {
    // #351 round 1: v_pk_mul_f16 v2, 1.0, 1.0 writes both halves of v2, so
    // the old destination is not read and v2 needs no declaration.
    #[allow(clippy::too_many_arguments)]
    const fn vop3p(
        op: u32,
        vdst: u32,
        src0: u32,
        src1: u32,
        src2: u32,
        neg: u8,
        neg_hi: u8,
        opsel: u8,
        opsel_hi: u8,
        clamp: bool,
    ) -> [u32; 2] {
        let w0 = 0xCC00_0000
            | (op << 16)
            | ((clamp as u32) << 15)
            | ((((opsel_hi as u32) >> 2) & 1) << 14)
            | (((opsel as u32) & 7) << 11)
            | (((neg_hi as u32) & 7) << 8)
            | vdst;
        let w1 = ((neg as u32 & 7) << 29)
            | (((opsel_hi as u32) & 3) << 27)
            | (src2 << 18)
            | (src1 << 9)
            | src0;
        [w0, w1]
    }
    let root = RootBlock::layout(&[], false).expect("empty root");
    // v3 = packed (1.0, 1.0); v_pk_mul_f16 v2, v3, v3 writes both halves.
    let mut words = vec![0x7E06_02FF, 0x3C00_3C00];
    words.extend(vop3p(0x10, 2, 259, 259, 0, 0, 0, 0, 0b111, false));
    words.extend_from_slice(&exp_inst(0, 0xF, 2, 2, 2, 2, false, true, true));
    words.push(S_ENDPGM);
    let program = build(&words, false);
    assert_eq!(program.blocks[0].insts[1].name(), "v_pk_mul_f16");
    let empty_io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let widths = ParamWidths::default().with_hardware_vgprs(4);
    let module = emit_fragment_root_with(&program, &empty_io, &root, &[], &widths)
        .expect("pk_mul writes both halves");
    dump_module("fs_undefined_input_packed_halves", &module.words);
    let mut mem = std::collections::BTreeMap::new();
    let outs = eval_spirv_stage(&module.words, &[], &mut mem, &[]);
    assert_eq!(outs[&(30, 0)], vec![0x3C00_3C00; 4]);
}
#[test]
fn group_info_in_a_graphics_stage_keeps_its_own_refusal() {
    // #351 round 1: a GroupInfo declaration is exempt from the
    // undefined-input gate, so the stage refusal still names it.
    let root = RootBlock::layout(&[], false).expect("empty root");
    let mut words = vec![0x0606_04F2]; // v_add_f32 v3, 1.0, v2
    words.extend_from_slice(&exp_inst(0, 0xF, 3, 3, 3, 3, false, true, true));
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let io = Io {
        inputs: vec![(input_of(&program, Reg::V(2)), Input::GroupInfo)],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let widths = ParamWidths::default().with_hardware_vgprs(4);
    match emit_fragment_root_with(&program, &io, &root, &[], &widths) {
        Err(ShaderError::Unsupported { what, .. }) => {
            assert_eq!(what, "group info in non-compute stage");
        }
        other => panic!("expected Unsupported(group info in non-compute stage), got {other:?}"),
    }
}
#[test]
fn sdwa_preserve_of_a_barycentric_vgpr_is_refused_when_read() {
    // #351 round 1 (finding 5): v_add_f32_sdwa v0, v1, v1 dst_sel:WORD_0
    // dst_unused:UNUSED_PRESERVE ; exp mrt0 v0, v0, v0, v0 (done).
    // The preserve keeps the high half of the barycentric v0 in every lane,
    // so the export reads raw barycentric bits.
    #[allow(clippy::too_many_arguments)]
    const fn sdwa_ext(
        src0: u32,
        s0: bool,
        src0_sel: u32,
        src0_sext: bool,
        src0_neg: bool,
        src0_abs: bool,
        src1_sel: u32,
        src1_sext: bool,
        src1_neg: bool,
        src1_abs: bool,
        dst_sel: u32,
        dst_unused: u32,
        clamp: bool,
        omod: u32,
    ) -> u32 {
        src0 | (dst_sel << 8)
            | (dst_unused << 11)
            | ((clamp as u32) << 13)
            | (omod << 14)
            | (src0_sel << 16)
            | ((src0_sext as u32) << 19)
            | ((src0_neg as u32) << 20)
            | ((src0_abs as u32) << 21)
            | ((s0 as u32) << 23)
            | (src1_sel << 24)
            | ((src1_sext as u32) << 27)
            | ((src1_neg as u32) << 28)
            | ((src1_abs as u32) << 29)
    }
    let root = RootBlock::layout(&[], false).expect("empty root");
    let mut words = vec![
        0x0600_02F9, // v_add_f32_sdwa v0, v1, v1
        sdwa_ext(
            1, false, 6, false, false, false, 6, false, false, false, 4, 2, false, 0,
        ),
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, 0, 0, 0, 0, false, true, true));
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let io = Io {
        inputs: vec![
            (
                input_of(&program, Reg::V(0)),
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 0,
                },
            ),
            (input_of(&program, Reg::V(1)), Input::Position(0)),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    match emit_fragment_root(&program, &io, &root, &[]) {
        Err(ShaderError::Unsupported { offset, what }) => {
            assert_eq!((offset, what), (8, "raw barycentric read"));
        }
        other => panic!("expected Unsupported(raw barycentric read), got {other:?}"),
    }
}
#[test]
fn a_temporary_at_or_past_the_hardware_vgpr_count_translates() {
    // Census shape (#351 owner decision): v0/v1 barycentric and v2/v3
    // position declared, hardware count 4. A masked write to v4 (at the
    // count) then a read of v4 translates: v4 is a general-purpose
    // temporary the hardware never initializes, so OpUndef is faithful.
    // The same program with count 5 refuses at the read of v4.
    let root = RootBlock::layout(&[], false).expect("empty root");
    let mut words = vec![
        vintrp(0, 7, 0, 0, 0), // v_interp_p1_f32 v7, v0, attr0.x
        vintrp(1, 7, 0, 0, 1), // v_interp_p2_f32 v7, v1, attr0.x
        0x060C_0702,           // v_add_f32 v6, v2, v3
        sop1(0x04, 12, EXEC_LO),
        vopc(0x11, 240, 3),
        vop1(0x01, 4, 240),
        sop1(0x04, EXEC_LO, 12),
        0x060A_08F2, // v_add_f32 v5, 1.0, v4
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, 5, 5, 5, 5, false, true, true));
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let io = Io {
        inputs: vec![
            (
                input_of(&program, Reg::V(0)),
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 0,
                },
            ),
            (
                input_of(&program, Reg::V(1)),
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 1,
                },
            ),
            (input_of(&program, Reg::V(2)), Input::Position(2)),
            (input_of(&program, Reg::V(3)), Input::Position(3)),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let widths = ParamWidths::default().with_hardware_vgprs(4);
    let module = emit_fragment_root_with(&program, &io, &root, &[], &widths)
        .expect("v4 is past the hardware count");
    dump_module("fs_hardware_temporary_at_count", &module.words);
    // With position w = 1.0 the compare enables the masked write, so the
    // export is deterministically 1.5 with no OpUndef relied on.
    let mut mem = std::collections::BTreeMap::new();
    let outs = eval_spirv_stage(
        &module.words,
        &[],
        &mut mem,
        &[(11, 15, [0, 0, 0, 1.0f32.to_bits()])],
    );
    assert_eq!(outs[&(30, 0)], vec![1.5f32.to_bits(); 4]);
    let widths5 = ParamWidths::default().with_hardware_vgprs(5);
    match emit_fragment_root_with(&program, &io, &root, &[], &widths5) {
        Err(ShaderError::Unsupported { offset, what }) => {
            assert_eq!((offset, what), (28, "undefined input register"));
        }
        other => panic!("expected Unsupported(undefined input register), got {other:?}"),
    }
}
#[test]
fn a_taint_carried_through_a_synthetic_selection_merge_is_refused() {
    // #351/#355: the reduced synthetic-selection-merge shape (multi-exit
    // loop, shared merge M also reached directly) with VGPR v4 carried
    // instead of s5. On the direct edge v4 is its undeclared input; the
    // synthetic merge phi at M carries it, and the read at M refuses.
    const fn s_mov_imm(dst: u8, imm: u8) -> u32 {
        0xBE80_0380 | ((dst as u32) << 16) | (imm as u32)
    }
    const fn s_add_u32_imm(dst: u8, src: u8, imm: u8) -> u32 {
        0x8000_0000 | ((dst as u32) << 16) | ((128 + imm as u32) << 8) | (src as u32)
    }
    const fn s_cmp_eq_imm(src: u8, imm: u8) -> u32 {
        0xBF06_0000 | ((128 + imm as u32) << 8) | (src as u32)
    }
    const fn s_cmp_lg_imm(src: u8, imm: u8) -> u32 {
        0xBF07_0000 | ((128 + imm as u32) << 8) | (src as u32)
    }
    const fn s_branch(simm16: i16) -> u32 {
        0xBF82_0000 | (simm16 as u16 as u32)
    }
    const fn s_cbranch_scc1(simm16: i16) -> u32 {
        0xBF85_0000 | (simm16 as u16 as u32)
    }
    const V_ADD_V4: u32 = 0x7E08_02F1; // v_mov_b32 v4, 1.0 (arms overwrite, never read)
    let mut words = vec![
        s_mov_imm(5, 0),
        s_mov_imm(4, 0),
        s_cmp_eq_imm(0, 0),
        s_cbranch_scc1(8), // -> M (12)
        s_cmp_eq_imm(1, 0),
        s_cbranch_scc1(10), // -> arm (16)
        V_ADD_V4,
        s_add_u32_imm(4, 4, 1),
        s_cmp_lg_imm(4, 3),
        s_cbranch_scc1(-6), // -> H (4)
        s_cmp_eq_imm(4, 3),
        s_cbranch_scc1(6), // -> B6 (18)
        0x060C_08F2,       // M: v_add_f32 v6, 1.0, v4
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, 6, 6, 6, 6, false, true, true));
    words.push(S_ENDPGM);
    words.extend([V_ADD_V4, s_branch(-8), V_ADD_V4, s_branch(-8)]);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert!(
        plan.merges.iter().any(|merge| merge.selection_x),
        "a synthetic selection merge: {:?}",
        plan.merges
    );
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    let empty_io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let widths = ParamWidths::default().with_hardware_vgprs(5);
    match emit_fragment_root_with(&program, &empty_io, &root, &bindings, &widths) {
        Err(ShaderError::Unsupported { offset, what }) => {
            assert_eq!((offset, what), (48, "undefined input register"));
        }
        other => panic!("expected Unsupported(undefined input register), got {other:?}"),
    }
}
#[test]
fn without_a_hardware_vgpr_count_the_gate_is_inert() {
    // #351 owner decision: with no count supplied the gate behaves
    // exactly as main did (the keeps-old OpUndef stands in), so the
    // counterexamples that refuse under a count translate here. Callers
    // that want the refusal supply the count from their input metadata.
    let root = RootBlock::layout(&[], false).expect("empty root");
    let empty_io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let mut words = vec![0x0606_04F2]; // v_add_f32 v3, 1.0, v2
    words.extend_from_slice(&exp_inst(0, 0xF, 3, 3, 3, 3, false, true, true));
    words.push(S_ENDPGM);
    let program = build(&words, false);
    // Exactly main's refusal for a direct read (the emitter's operand
    // check, since no keeps_old definition exists): the gate adds nothing.
    match emit_fragment_root(&program, &empty_io, &root, &[]) {
        Err(ShaderError::Unsupported { offset, what }) => {
            assert_eq!((offset, what), (0, "operand is not defined"));
        }
        other => panic!("expected Unsupported(operand is not defined), got {other:?}"),
    }

    let mut words = vec![
        sop1(0x04, 12, EXEC_LO),
        vopc(0x11, 240, 3),
        vop1(0x01, 2, 240),
        sop1(0x04, EXEC_LO, 12),
        0x0608_04F2, // v_add_f32 v4, 1.0, v2
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, 4, 4, 4, 4, false, true, true));
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let io = Io {
        inputs: vec![(input_of(&program, Reg::V(3)), Input::Position(1))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_fragment_root(&program, &io, &root, &[])
        .expect("no count supplied: masked-write read translates as on main");
    dump_module("fs_no_hardware_count_masked", &module.words);
    // With position y = 1.0 the compare is true, so the lane overwrites v2
    // and the export is deterministically 1.5, with no OpUndef relied on.
    let mut mem = std::collections::BTreeMap::new();
    let outs = eval_spirv_stage(
        &module.words,
        &[],
        &mut mem,
        &[(11, 15, [0, 1.0f32.to_bits(), 0, 0])],
    );
    assert_eq!(outs[&(30, 0)], vec![1.5f32.to_bits(); 4]);
}

#[test]
fn slice_1a_f32_p1_algebraic_and_ssa_pairing_parity() {
    let root = RootBlock::layout(&[RootShape::Constants(1)], false).expect("root");
    let bindings = [(0u8, SgprBinding::Constant { field: 0, dword: 0 })];
    let io_for = |program: &Program| {
        let mut inputs = Vec::new();
        for (reg, input) in [
            (
                0,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 0,
                },
            ),
            (
                1,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 1,
                },
            ),
            (3, Input::Position(1)),
        ] {
            if let Some((_, val)) = program.inputs.iter().find(|(r, _)| *r == Reg::V(reg)) {
                inputs.push((*val, input));
            }
        }
        Io {
            inputs,
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        }
    };
    let emit = |words: &[u32]| {
        let mut code = words.to_vec();
        code.push(S_ENDPGM);
        let program = build(&code, false);
        emit_fragment_root(&program, &io_for(&program), &root, &bindings)
    };
    let err = |words: &[u32]| match emit(words) {
        Err(ShaderError::Unsupported { what, .. }) => what,
        other => panic!("expected Unsupported, got {other:?}"),
    };

    // 1. Regression guard: plain v_interp_p1_f32 -> v_interp_p2_f32 under
    //    !uses_exec emits zero OpCopyObject (structural invariant: plain f32
    //    fragment dumps stay word-identical to main).
    let plain = [
        vintrp(0, 4, 0, 0, 0),
        vintrp(1, 4, 0, 0, 1),
        exp_inst(0, 0xF, 4, 4, 4, 4, false, true, true)[0],
        exp_inst(0, 0xF, 4, 4, 4, 4, false, true, true)[1],
    ];
    let plain_mod = emit(&plain).expect("plain f32 pair");
    dump_module("fs_slice1a_plain_f32_no_copy_obj", &plain_mod.words);
    assert!(
        !instructions(&plain_mod.words)
            .iter()
            .any(|(op, _)| *op == OP_COPY_OBJECT),
        "plain !uses_exec f32 interp must emit zero OpCopyObject"
    );

    // 2. Dead overwrites of f32 p1 under !uses_exec, uses_exec, and
    //    narrowed-EXEC followed by full-active cleanup.
    for (tag, use_exec) in [("no_exec", false), ("uses_exec", true)] {
        let mut dead_mov = Vec::new();
        if use_exec {
            dead_mov.extend([
                sop1(0x04, 12, EXEC_LO),
                vopc(0x11, 240, 3),
                sop1(0x04, EXEC_LO, 12),
            ]);
        }
        dead_mov.extend([
            vintrp(0, 4, 0, 0, 0),
            vop1(0x01, 4, 242), // v_mov_b32 v4, 1.0
        ]);
        dead_mov.extend(exp_inst(0, 0xF, 4, 4, 4, 4, false, true, true));
        let m = emit(&dead_mov).expect(tag);
        dump_module(&format!("fs_slice1a_dead_f32_{tag}"), &m.words);
        let mut mem = std::collections::BTreeMap::new();
        let outs = eval_spirv_stage(
            &m.words,
            &[0],
            &mut mem,
            &[(11, 15, [0, 1.0f32.to_bits(), 0, 0])],
        );
        assert_eq!(outs[&(30, 0)], vec![1.0f32.to_bits(); 4]);
    }

    // Narrowed overwrite without full cleanup -> refused "unpaired interp p1";
    // with full-active v_mov_b32 v4, 2.0 cleanup -> exports 2.0.
    let mut narrow_dirty = vec![
        vintrp(0, 4, 0, 0, 0),
        sop1(0x04, 12, EXEC_LO),
        vopc(0x11, 240, 3),
        vop1(0x01, 4, 242),
        sop1(0x04, EXEC_LO, 12),
    ];
    let mut narrow_dirty_exp = narrow_dirty.clone();
    narrow_dirty_exp.extend(exp_inst(0, 0xF, 4, 4, 4, 4, false, true, true));
    assert_eq!(err(&narrow_dirty_exp), "unpaired interp p1");

    narrow_dirty.push(vop1(0x01, 4, 244)); // v_mov_b32 v4, 2.0
    narrow_dirty.extend(exp_inst(0, 0xF, 4, 4, 4, 4, false, true, true));
    let clean_mod = emit(&narrow_dirty).expect("narrow overwrite + full cleanup");
    dump_module("fs_slice1a_dead_f32_narrow_cleaned", &clean_mod.words);
    let mut mem = std::collections::BTreeMap::new();
    let outs = eval_spirv_stage(
        &clean_mod.words,
        &[0],
        &mut mem,
        &[(11, 15, [0, 1.0f32.to_bits(), 0, 0])],
    );
    assert_eq!(outs[&(30, 0)], vec![2.0f32.to_bits(); 4]);

    // 3. Dead mixed Phi(p1_f32, 1.0) overwritten by v_mov_b32 v4, 3.0 -> 3.0;
    //    live mixed Phi exported -> refused "unpaired interp p1".
    let mut dead_phi_words = vec![
        0xBF06_8000, // s_cmp_eq_u32 s0, 0
        0xBF84_0002, // s_cbranch_scc0 +2
        vintrp(0, 4, 0, 0, 0),
        0xBF82_0001, // s_branch +1
        vop1(0x01, 4, 242),
        vop1(0x01, 4, 255),
        3.0f32.to_bits(),
    ];
    dead_phi_words.extend(exp_inst(0, 0xF, 4, 4, 4, 4, false, true, true));
    let dead_phi_mod = emit(&dead_phi_words).expect("dead mixed phi");
    dump_module("fs_slice1a_dead_mixed_phi_f32", &dead_phi_mod.words);
    for flag in [0u32, 1] {
        let mut mem = std::collections::BTreeMap::new();
        let outs = eval_spirv_stage(&dead_phi_mod.words, &[flag], &mut mem, &[]);
        assert_eq!(outs[&(30, 0)], vec![3.0f32.to_bits(); 4]);
    }

    let mut live_phi_exp = vec![
        0xBF06_8000,
        0xBF84_0002,
        vintrp(0, 4, 0, 0, 0),
        0xBF82_0001,
        vop1(0x01, 4, 242),
    ];
    live_phi_exp.extend(exp_inst(0, 0xF, 4, 4, 4, 4, false, true, true));
    assert_eq!(err(&live_phi_exp), "unpaired interp p1");

    // 4. Transparent copy v_mov_b32 + hoisted p1 in a 2-iteration loop -> 2.0 * attr0.x.
    let mut loop_copy = vec![
        vintrp(0, 4, 0, 0, 0),  // v_interp_p1_f32 v4, v0, attr0.x
        vop1(0x01, 6, 128),     // v_mov_b32 v6, 0.0
        sop1(0x03, 4, 0x80),    // s_mov_b32 s4, 0
        vop1(0x01, 5, 256 + 4), // loop (offset 12): v_mov_b32 v5, v4
        vintrp(1, 5, 0, 0, 1),  // v_interp_p2_f32 v5, v1, attr0.x
        0x060C_0B05,            // v_add_f32 v6, v5, v6
        0x8004_8104,            // s_add_u32 s4, s4, 1
        0xBF0A_8204,            // s_cmp_lt_u32 s4, 2
        0xBF85_FFFA,            // s_cbranch_scc1 -6 -> offset 12
    ];
    loop_copy.extend(exp_inst(0, 0xF, 6, 6, 6, 6, false, true, true));
    let loop_mod = emit(&loop_copy).expect("hoisted p1 loop copy");
    dump_module("fs_slice1a_hoisted_p1_loop_copy", &loop_mod.words);
    let mut mem = std::collections::BTreeMap::new();
    let outs = eval_spirv_stage(
        &loop_mod.words,
        &[0],
        &mut mem,
        &[(30, 0, [0.375f32.to_bits(), 0, 0, 0])],
    );
    assert_eq!(outs[&(30, 0)], vec![0.75f32.to_bits(); 4]);

    // 5. Homogeneous v_cndmask_b32 -> p2 succeeds; heterogeneous -> refused;
    //    modifier on copy (neg on v_mov_b32 via VOP3) -> refused.
    let mut hom_cnd = vec![
        vintrp(0, 4, 0, 0, 0),
        vop1(0x01, 5, 256 + 4), // v_mov_b32 v5, v4
        vopc(0x01, 240, 3),     // v_cmp_lt_f32 vcc, 0.5, v3
        0x020C_0B04,            // v_cndmask_b32 v6, v4, v5, vcc
        vintrp(1, 6, 0, 0, 1),  // v_interp_p2_f32 v6, v1, attr0.x
    ];
    hom_cnd.extend(exp_inst(0, 0xF, 6, 6, 6, 6, false, true, true));
    let hom_mod = emit(&hom_cnd).expect("homogeneous v_cndmask_b32");
    dump_module("fs_slice1a_homogeneous_cndmask", &hom_mod.words);
    let mut mem = std::collections::BTreeMap::new();
    let outs = eval_spirv_stage(
        &hom_mod.words,
        &[0],
        &mut mem,
        &[
            (11, 15, [0, 1.0f32.to_bits(), 0, 0]),
            (30, 0, [0.625f32.to_bits(), 0, 0, 0]),
        ],
    );
    assert_eq!(outs[&(30, 0)], vec![0.625f32.to_bits(); 4]);

    let mut het_cnd = vec![
        vintrp(0, 4, 0, 0, 0),
        vop1(0x01, 5, 242),
        vopc(0x01, 240, 3),
        0x020C_0B04, // v_cndmask_b32 v6, v4, v5, vcc
        vintrp(1, 6, 0, 0, 1),
    ];
    het_cnd.extend(exp_inst(0, 0xF, 6, 6, 6, 6, false, true, true));
    assert_eq!(err(&het_cnd), "unpaired interp p1");

    // VOP3 v_mov_b32 v5, -v4 (neg bit 0 in word 1 bit 29) -> refused "unpaired interp p1".
    let mut mod_copy = vec![
        vintrp(0, 4, 0, 0, 0),
        0xD541_0005, // VOP3 v_mov_b32 v5, ...
        (1 << 29) | (256 + 4),
        vintrp(1, 5, 0, 0, 1),
    ];
    mod_copy.extend(exp_inst(0, 0xF, 5, 5, 5, 5, false, true, true));
    assert_eq!(err(&mod_copy), "unpaired interp p1");

    // 6. EXEC save/restore bracket between p1_f32 and p2_f32 (all_active ->
    //    restored all_active with matching WQM state) -> succeeds;
    //    HelperOff p1 -> s_wqm_b64 -> WqmWide p2 -> refused "interp pair exec mismatch";
    //    all_active p1_f32 -> narrowed p2_f32 -> refused "interp pair exec mismatch".
    let mut bracket = vec![
        vintrp(0, 4, 0, 0, 0),
        sop1(0x04, 12, EXEC_LO),
        vopc(0x11, 240, 3),
        vop1(0x01, 5, 242),
        sop1(0x04, EXEC_LO, 12),
        vintrp(1, 4, 0, 0, 1),
    ];
    bracket.extend(exp_inst(0, 0xF, 4, 4, 4, 4, false, true, true));
    let bracket_mod = emit(&bracket).expect("exec save/restore bracket");
    dump_module("fs_slice1a_exec_bracket", &bracket_mod.words);
    let mut mem = std::collections::BTreeMap::new();
    let outs = eval_spirv_stage(
        &bracket_mod.words,
        &[0],
        &mut mem,
        &[
            (11, 15, [0, 1.0f32.to_bits(), 0, 0]),
            (30, 0, [0.875f32.to_bits(), 0, 0, 0]),
        ],
    );
    assert_eq!(outs[&(30, 0)], vec![0.875f32.to_bits(); 4]);

    let mut helper_mismatch = vec![
        vintrp(0, 4, 0, 0, 0),        // HelperOff all_active
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec -> WqmWide all_active
        vintrp(1, 4, 0, 0, 1),
    ];
    helper_mismatch.extend(exp_inst(0, 0xF, 4, 4, 4, 4, false, true, true));
    assert_eq!(err(&helper_mismatch), "interp pair exec mismatch");

    let mut narrow_p2 = vec![
        vintrp(0, 4, 0, 0, 0),
        sop1(0x04, 12, EXEC_LO),
        vopc(0x11, 240, 3),
        vintrp(1, 4, 0, 0, 1),
        sop1(0x04, EXEC_LO, 12),
    ];
    narrow_p2.extend(exp_inst(0, 0xF, 4, 4, 4, 4, false, true, true));
    assert_eq!(err(&narrow_p2), "interp pair exec mismatch");
}

/// Mirror of `gfxstage`'s `verify_fragment_unpaired_interp_p1` shader word for
/// word (`bin/gfxstage.rs`; change both).
#[test]
fn the_gfxstage_unpaired_interp_p1_shader_matches_the_model() {
    let mut words = vec![
        vintrp(0, 4, 0, 0, 0),
        vop1(0x01, 4, 242),
        0xBF06_8002,
        0xBF84_0002,
        vintrp(0, 8, 0, 1, 0),
        0xBF82_0001,
        vop1(0x01, 8, 240),
        vop1(0x01, 8, 128),
        vintrp(0, 6, 1, 0, 0),
        sop1(0x04, 12, EXEC_LO),
        vopc(0x11, 240, 4),
        vop1(0x01, 8, 128),
        sop1(0x04, EXEC_LO, 12),
        vop1(0x01, 7, 256 + 6),
        vop1(0x01, 9, 256 + 6),
        vopc(0x01, 240, 4),
        0x0214_1307,
        vintrp(1, 10, 1, 0, 1),
        vintrp(0, 11, 1, 1, 0),
        vop1(0x01, 12, 256 + 11),
        vintrp(1, 12, 1, 1, 1),
        vintrp(0, 13, 1, 2, 0),
        vintrp(1, 13, 1, 2, 1),
        vop1(0x01, 14, 242),
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, 10, 12, 13, 14, false, true, true));
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let io = Io {
        inputs: vec![
            (
                input_of(&program, Reg::V(0)),
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 0,
                },
            ),
            (
                input_of(&program, Reg::V(1)),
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
    let root = RootBlock::layout(&[RootShape::Constants(16)], true).expect("root");
    let bindings = [(2u8, SgprBinding::Constant { field: 0, dword: 2 })];
    let module = emit_fragment_root(&program, &io, &root, &bindings).expect("demo fs");
    dump_module("fs_slice1a_gfxstage_demo", &module.words);

    for flag in [0u32, 1] {
        let mut push = [0u32; 16];
        push[2] = flag;
        let mut mem = std::collections::BTreeMap::new();
        let outs = eval_spirv_stage(
            &module.words,
            &push,
            &mut mem,
            &[(
                30,
                1,
                [
                    0.75f32.to_bits(),
                    0.875f32.to_bits(),
                    0.625f32.to_bits(),
                    1.0f32.to_bits(),
                ],
            )],
        );
        assert_eq!(
            outs[&(30, 0)],
            vec![
                0.75f32.to_bits(),
                0.875f32.to_bits(),
                0.625f32.to_bits(),
                1.0f32.to_bits(),
            ],
            "flag={flag}"
        );
    }
}

#[test]
fn multi_exit_loop_with_dead_f32_p1_under_no_exec_emits_valid_spirv() {
    // Multi-exit loop under `!uses_exec` where exit 1 writes a dead
    // `v_interp_p1_f32 v4` (not in `self.live`), while exit 2 sets `v4 = 2.0`
    // and reads `v4` at its target. `structure.rs` `multi_merge_block` must
    // treat the omitted dead `v_interp_p1_f32` as `dead_phis` rather than
    // emitting an undefined SSA id in `OpPhi`.
    let mut words = vec![
        vop1(0x01, 4, 240),    // 0: v4 = 0.5
        0xBF06_8000,           // 1 (H): s_cmp_eq_u32 s0, 0
        0xBF84_0003,           // 2: s_cbranch_scc0 +3 -> 6
        0xBF06_8101,           // 3: s_cmp_eq_u32 s1, 1
        0xBF84_0003,           // 4: s_cbranch_scc0 +3 -> 8
        0xBF82_FFFB,           // 5: s_branch -> 1
        vintrp(0, 4, 0, 0, 0), // 6 (exit1): dead v_interp_p1_f32 v4
        0xBF82_0002,           // 7: s_branch -> 10
        vop1(0x01, 4, 244),    // 8 (exit2): v4 = 2.0
        0xBF82_0004,           // 9: s_branch -> 14 (skips 10,11,12,13)
        vop1(0x01, 4, 242),    // 10 (E1): v4 = 1.0
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, 4, 4, 4, 4, false, true, true)); // 11..12
    words.push(S_ENDPGM); // 13
    // 14 (E2): add 1.0 + v4 and export (so v4 has a live phi/use in E2)
    words.push(0x0608_08F2); // 14: v_add_f32 v4, 1.0, v4
    words.extend_from_slice(&exp_inst(0, 0xF, 4, 4, 4, 4, false, true, true)); // 15..16
    words.push(S_ENDPGM); // 17

    let program = build(&words, false);
    let io = Io {
        inputs: vec![(
            input_of(&program, Reg::V(0)),
            Input::Barycentric {
                kind: Barycentric::PerspectiveCenter,
                index: 0,
            },
        )],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    let module = emit_fragment_root(&program, &io, &root, &bindings).expect("multi-exit dead p1");
    dump_module("fs_slice1a_multi_exit_dead_p1", &module.words);
    let mut mem = std::collections::BTreeMap::new();
    // s0 != 0 -> exit1 -> E1 -> 1.0
    assert_eq!(
        eval_spirv_stage(&module.words, &[1, 1], &mut mem, &[])[&(30, 0)],
        vec![1.0f32.to_bits(); 4]
    );
    // s0 == 0, s1 != 1 -> exit2 -> E2 -> 1.0 + 2.0 = 3.0
    assert_eq!(
        eval_spirv_stage(&module.words, &[0, 0], &mut mem, &[])[&(30, 0)],
        vec![3.0f32.to_bits(); 4]
    );
}

#[test]
fn barycentric_copy_and_half_mov_coexist_with_f32_interp_and_preserve_conflicts() {
    let root = RootBlock::layout(&[], false).expect("empty root");
    let widths = ParamWidths::with_half_rows([1]);

    // Copied entry barycentrics (v_mov_b32 v4, v0) on 32-bit attr0 + flat 16-bit
    // `v_interp_mov_f32` on half row attr1 (zero FragmentBarycentricKHR capability).
    let mut words = vec![
        vop1(0x01, 4, 256 + 0), // v_mov_b32 v4, v0
        vintrp(0, 2, 0, 0, 4),  // v_interp_p1_f32 v2, v4, attr0.x
        vintrp(1, 2, 0, 0, 1),  // v_interp_p2_f32 v2, v1, attr0.x
        vintrp(2, 3, 1, 0, 2),  // v_interp_mov_f32 v3, p0, attr1.x (16-bit row!)
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, 2, 3, 2, 3, false, true, true));
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let io = Io {
        inputs: vec![
            (
                input_of(&program, Reg::V(0)),
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 0,
                },
            ),
            (
                input_of(&program, Reg::V(1)),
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
    let module = emit_fragment_root_with(&program, &io, &root, &[], &widths)
        .expect("copied barycentric + 16-bit v_interp_mov_f32");
    dump_module("fs_tail1_copy_and_half_mov", &module.words);
    let mut mem = std::collections::BTreeMap::new();
    let out = eval_spirv_stage(
        &module.words,
        &[],
        &mut mem,
        &[
            (30, 0, [3.25f32.to_bits(), 0, 0, 0]),
            (30, 1, [0x3F80_0000, 0xC000_0000, 0, 0]), // 1.0h (0x3C00), -2.0h (0xC000)
        ],
    );
    assert_eq!(out[&(30, 0)][0], 3.25f32.to_bits());
    assert_eq!(out[&(30, 0)][1], 0xC000_3C00);

    // Mixing Flat `v_interp_mov_f32` (16-bit chan 0) and smooth `v_interp_p1_f32` (32-bit chan 1)
    // on the same non-promoted Location stays refused `"conflicting interpolation mode"`.
    let mut conflict = vec![
        vintrp(2, 3, 0, 0, 2), // Flat on attr0.x (16-bit)
        vintrp(0, 2, 0, 1, 0), // Smooth on attr0.y (32-bit)
        vintrp(1, 2, 0, 1, 1),
    ];
    conflict.extend_from_slice(&exp_inst(0, 0xF, 2, 3, 2, 3, false, true, true));
    conflict.push(S_ENDPGM);
    let c_prog = build(&conflict, false);
    let c_io = Io {
        inputs: vec![
            (
                input_of(&c_prog, Reg::V(0)),
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 0,
                },
            ),
            (
                input_of(&c_prog, Reg::V(1)),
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
    let mixed_w = ParamWidths::default().with_half_row_masks([(0, 0b0001)]);
    match emit_fragment_root_with(&c_prog, &c_io, &root, &[], &mixed_w) {
        Err(ShaderError::Unsupported { what, .. }) => {
            assert_eq!(what, "conflicting interpolation mode");
        }
        other => panic!("expected conflicting interpolation mode, got {other:?}"),
    }
}
