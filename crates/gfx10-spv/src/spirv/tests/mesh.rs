//! RFC 0014 S8a: the one-wave `MeshEXT` stage. Every test runs the emitted
//! module through the lane-lockstep interpreter and compares the output
//! arrays and the `OpSetMeshOutputsEXT` operands with a model written from the
//! RFC's rules (sections 5.4 to 5.6), not from the lowering; every refusal
//! asserts its `what`.

use super::*;
use crate::Usage;
use crate::io::{Input, Io, Target};

const S_ENDPGM: u32 = 0xBF81_0000;
const M0: u32 = 124;
const VMAX: usize = 8;
const PMAX: usize = 4;

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0
}

const fn exp_inst(target: u32, en: u32, v: [u32; 4], compr: bool) -> [u32; 2] {
    let w0 = 0xF800_0000 | ((compr as u32) << 10) | (target << 4) | en;
    [w0, (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0]]
}

const fn sendmsg(imm: u32) -> u32 {
    0xBF90_0000 | imm
}

/// `v_mbcnt_lo_u32_b32 v<vdst>, <mask>, 0`.
const fn mbcnt_lo(vdst: u32, mask: u32) -> [u32; 2] {
    [0xD765_0000 | vdst, (128 << 9) | mask]
}

const ALL_ONES: u32 = 193;
const NO_EXPORT: u32 = 0;

fn shape() -> MeshShape {
    MeshShape {
        group_size: 32,
        max_vertices: VMAX as u32,
        max_primitives: PMAX as u32,
        topology: MeshTopology::Triangles,
        lds_bytes: 0,
    }
}

fn root() -> (RootBlock, [(u8, SgprBinding); 1]) {
    let root = RootBlock::layout(&[RootShape::Constants(1)], false).expect("root");
    (root, [(2, SgprBinding::Constant { field: 0, dword: 0 })])
}

/// `s_mov_b32 m0, s2 ; s_sendmsg 9 ; lane = v_mbcnt(-1, 0)` (v1), then the
/// vertex values `(float(lane), 2.0, 0.0, 1.0)` in v2, v3, v4, v8 and the
/// primitive word `lane | (lane + 1) << 10 | (lane + 2) << 20` in v14.
fn prologue() -> Vec<u32> {
    let mut w = vec![sop1(3, M0, 2), sendmsg(9)];
    w.extend(mbcnt_lo(1, ALL_ONES));
    w.extend([
        vop1(6, 2, 256 + 1),   // v_cvt_f32_u32 v2, v1
        vop1(1, 3, 244),       // v_mov_b32 v3, 2.0
        vop1(1, 4, 128),       // v_mov_b32 v4, 0
        vop1(1, 8, 242),       // v_mov_b32 v8, 1.0
        vop2(37, 9, 129, 1),   // v_add_nc_u32 v9, 1, v1
        vop2(26, 10, 138, 9),  // v_lshlrev_b32 v10, 10, v9
        vop2(37, 11, 130, 1),  // v_add_nc_u32 v11, 2, v1
        vop2(26, 12, 148, 11), // v_lshlrev_b32 v12, 20, v11
        vop2(28, 13, 256 + 1, 10),
        vop2(28, 14, 256 + 13, 12),
    ]);
    w
}

fn exports(words: &mut Vec<u32>) {
    words.extend(exp_inst(12, 0xF, [2, 3, 4, 8], false));
    words.extend(exp_inst(32, 0xF, [2, 3, 4, 8], false));
    words.extend(exp_inst(
        20,
        0x1,
        [14, NO_EXPORT, NO_EXPORT, NO_EXPORT],
        false,
    ));
}

fn triangle_words() -> Vec<u32> {
    let mut w = prologue();
    exports(&mut w);
    w.push(S_ENDPGM);
    w
}

fn io_of(program: &Program) -> Io {
    Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: program_exports(program),
        initialized_sgprs: None,
    }
}

/// The program's exports as the container metadata records them. The mesh
/// emitter reads the `exp` instructions themselves; `Io::exports` only has to
/// not name a per-primitive row.
fn program_exports(_program: &Program) -> Vec<crate::io::Export> {
    Vec::new()
}

fn emit(program: &Program, io: &Io, tag: &str, options: MeshOptions) -> SpirvModule {
    let (root, bindings) = root();
    let module =
        emit_mesh_root(program, io, &root, &bindings, shape(), options).expect("mesh emit");
    dump_module(tag, &module.words);
    module
}

fn refuse(words: &[u32], io: impl FnOnce(&Program) -> Io, shape: MeshShape) -> &'static str {
    let program = build(words, false);
    let io = io(&program);
    let (root, bindings) = root();
    match emit_mesh_root(
        &program,
        &io,
        &root,
        &bindings,
        shape,
        MeshOptions::default(),
    ) {
        Err(ShaderError::Unsupported { what, .. }) => what,
        other => panic!("expected a refusal, got {:?}", other.map(|m| m.words.len())),
    }
}

fn m0(vertices: u32, primitives: u32) -> u32 {
    vertices | primitives << 12
}

type Outputs = std::collections::HashMap<(u32, u32), Vec<u32>>;

fn run(module: &SpirvModule, m0_value: u32, inputs: &[(u32, u32, [u32; 4])]) -> Outputs {
    let mut memory = std::collections::BTreeMap::new();
    eval_spirv_stage_wave(&module.words, &[m0_value], 32, &mut memory, inputs)
}

fn positions(out: &Outputs) -> &[u32] {
    &out[&(11, 0)]
}

fn indices(out: &Outputs) -> &[u32] {
    &out[&(11, 5296)]
}

fn counts(out: &Outputs) -> (u32, u32) {
    let c = &out[&MESH_COUNTS_KEY];
    (c[0], c[1])
}

fn f(x: f32) -> u32 {
    x.to_bits()
}

/// The model of RFC 0014 sections 5.4 to 5.6 for the triangle program: vertex
/// `n < V'` is `(n, 2, 0, 1)`, primitive `n < P'` is `(n, n+1, n+2)` unless
/// its highest index is `>= V'`, slots at or past the counts stay zero.
fn model(v: u32, p: u32) -> (Vec<u32>, Vec<u32>) {
    let (v, p) = (v.min(VMAX as u32), p.min(PMAX as u32));
    let (v, p) = if v == 0 { (0, 0) } else { (v, p) };
    let mut pos = vec![0; VMAX * 4];
    for n in 0..v.min(32) as usize {
        pos[n * 4..n * 4 + 4].copy_from_slice(&[f(n as f32), f(2.0), f(0.0), f(1.0)]);
    }
    // Section 5.6: a primitive whose highest index is at or past V' is culled
    // and written as (0, 0, 0).
    let mut idx = vec![0; PMAX * 3];
    for n in 0..p.min(32) as usize {
        if n as u32 + 2 < v {
            idx[n * 3..n * 3 + 3].copy_from_slice(&[n as u32, n as u32 + 1, n as u32 + 2]);
        }
    }
    (pos, idx)
}

#[test]
fn a_triangle_writes_its_vertices_and_primitive_and_sets_the_counts() {
    let program = build(&triangle_words(), false);
    let module = emit(
        &program,
        &io_of(&program),
        "mesh_triangle",
        MeshOptions::default(),
    );
    let out = run(&module, m0(3, 1), &[]);
    let (pos, idx) = model(3, 1);
    assert_eq!(counts(&out), (3, 1));
    assert_eq!(positions(&out), pos);
    assert_eq!(indices(&out), idx);
    // `param0` holds the same four floats per vertex.
    assert_eq!(out[&(30, 0)], pos);
}

#[test]
fn counts_clamp_to_the_declared_maxima_and_no_vertices_means_no_primitives() {
    let program = build(&triangle_words(), false);
    let module = emit(
        &program,
        &io_of(&program),
        "mesh_clamp",
        MeshOptions::default(),
    );
    // Requested counts above the maxima set the maxima; every vertex and
    // primitive slot the lanes cover is written.
    let out = run(&module, m0(1000, 999), &[]);
    assert_eq!(counts(&out), (VMAX as u32, PMAX as u32));
    let (pos, idx) = model(1000, 999);
    assert_eq!(positions(&out), pos);
    assert_eq!(indices(&out), idx);
    // No vertices: the primitive count is zero whatever was asked (5.4), and
    // nothing is written.
    let out = run(&module, m0(0, 3), &[]);
    assert_eq!(counts(&out), (0, 0));
    assert!(positions(&out).iter().all(|&w| w == 0));
    assert!(indices(&out).iter().all(|&w| w == 0));
    // Vertices but no primitives.
    let out = run(&module, m0(2, 0), &[]);
    assert_eq!(counts(&out), (2, 0));
    assert!(indices(&out).iter().all(|&w| w == 0));
    let (pos, _) = model(2, 0);
    assert_eq!(positions(&out), pos);
}

#[test]
fn lanes_past_the_vertex_and_primitive_counts_write_nothing() {
    let program = build(&triangle_words(), false);
    let module = emit(
        &program,
        &io_of(&program),
        "mesh_guard",
        MeshOptions::default(),
    );
    for (v, p) in [(1, 1), (5, 2), (8, 4), (7, 3)] {
        let out = run(&module, m0(v, p), &[]);
        let (pos, idx) = model(v, p);
        assert_eq!(counts(&out), (v, p));
        assert_eq!(positions(&out), pos, "V {v} P {p}");
        assert_eq!(indices(&out), idx, "V {v} P {p}");
    }
}

#[test]
fn a_primitive_no_lane_exports_is_zeroed_and_a_cull_bit_zeroes_it() {
    // Only lane 0 runs (v_cmpx_eq_u32 0, v1), so primitive 1 of 2 is never
    // exported: its slot is initialised to (0, 0, 0) (5.4).
    let mut w = prologue();
    w.push(vopc(0xD2, 128, 1));
    exports(&mut w);
    w.push(S_ENDPGM);
    let program = build(&w, false);
    let module = emit(
        &program,
        &io_of(&program),
        "mesh_uncovered",
        MeshOptions::default(),
    );
    let out = run(&module, m0(3, 2), &[]);
    assert_eq!(counts(&out), (3, 2));
    assert_eq!(&indices(&out)[..3], [0, 1, 2]);
    assert_eq!(&indices(&out)[3..6], [0; 3]);
    let (pos, _) = model(3, 2);
    // Only vertex 0 was exported; remaining allocated vertices are initialized
    // to clip-space origin (0.0, 0.0, 0.0, 1.0).
    assert_eq!(&positions(&out)[..4], &pos[..4]);
    let origin = [f(0.0), f(0.0), f(0.0), f(1.0)];
    for chunk in positions(&out)[4..12].chunks_exact(4) {
        assert_eq!(chunk, &origin, "initialized unexported vertex");
    }
    assert!(positions(&out)[12..].iter().all(|&w| w == 0));

    // Bit 31 of the primitive word culls (the decoder's convention) as the
    // degenerate triangle: there is no CullPrimitiveEXT output (section 12.5).
    let mut w = prologue();
    w.extend([vop2(28, 14, 255, 14), 0x8000_0000]);
    exports(&mut w);
    w.push(S_ENDPGM);
    let program = build(&w, false);
    let module = emit(
        &program,
        &io_of(&program),
        "mesh_cull_bit",
        MeshOptions::default(),
    );
    let out = run(&module, m0(3, 2), &[]);
    // A culled primitive is written as (0, 0, 0) (section 5.6).
    assert_eq!(&indices(&out)[..6], [0; 6]);
}

#[test]
fn indices_are_masked_to_nine_bits_and_flip_y_negates_position_y() {
    // Bit 9 is not part of index 0's nine-bit field: the word `0x200 | ...`
    // still names vertex 0, and the primitive is not culled (its indices are kept).
    let mut w = prologue();
    w.extend([vop2(28, 14, 255, 14), 0x0000_0200]);
    exports(&mut w);
    w.push(S_ENDPGM);
    let program = build(&w, false);
    let module = emit(
        &program,
        &io_of(&program),
        "mesh_mask",
        MeshOptions::default(),
    );
    let out = run(&module, m0(3, 1), &[]);
    assert_eq!(&indices(&out)[..3], [0, 1, 2]);

    let program = build(&triangle_words(), false);
    let module = emit(
        &program,
        &io_of(&program),
        "mesh_flip_y",
        MeshOptions { flip_y: true },
    );
    let out = run(&module, m0(3, 1), &[]);
    let pos = positions(&out);
    for n in 0..3 {
        assert_eq!(pos[n * 4 + 1], f(-2.0), "flipped y of vertex {n}");
        assert_eq!(pos[n * 4], f(n as f32));
    }
    // A parameter is not flipped.
    assert_eq!(out[&(30, 0)][1], f(2.0));
}

#[test]
fn the_group_id_is_the_flattened_workgroup_id_times_the_group_size() {
    // v5 carries `Input::MeshGroup`; export it as position x of every vertex.
    let mut w = vec![sop1(3, M0, 2), sendmsg(9), vop1(6, 6, 256 + 5)];
    w.extend(exp_inst(12, 0xF, [6, 6, 6, 6], false));
    w.push(S_ENDPGM);
    let program = build(&w, false);
    let mut io = io_of(&program);
    io.inputs
        .push((input_of(&program, Reg::V(5)), Input::MeshGroup));
    let module = emit(&program, &io, "mesh_group", MeshOptions::default());
    let (root, _) = root();
    let _ = root;
    // WorkgroupId (2, 1, 0) of NumWorkgroups (4, 3, 1): (2 + 1 * 4 + 0 * 12) * 32.
    let out = run(
        &module,
        m0(2, 0),
        &[(11, 26, [2, 1, 0, 0]), (11, 24, [4, 3, 1, 0])],
    );
    let want = f(((2 + 4) * 32) as f32);
    assert_eq!(&positions(&out)[..8], [want; 8]);
    // A different 3-D id: (1, 2, 1) of (4, 3, 2): 1 + 2 * 4 + 1 * 12 = 21.
    let out = run(
        &module,
        m0(1, 0),
        &[(11, 26, [1, 2, 1, 0]), (11, 24, [4, 3, 2, 0])],
    );
    assert_eq!(positions(&out)[0], f((21 * 32) as f32));
}

#[test]
fn wave32_high_mask_half_restored_to_exec_does_not_bypass_undefined_input_gate() {
    // Regression for #421 review: in wave32, the high dword of a saved mask
    // pair (e.g. `s13` from `s_mov_b64 s[12:13], exec` or `s_and_saveexec_b64`,
    // or `exec_hi`) is 0x0000_0000 (`mask_high`). `augment_all_active` must not
    // propagate high dwords into `all_active` via `_b32` restores to `exec_lo`.
    const EXEC_LO: u32 = 126;
    let widths = ParamWidths::default().with_hardware_vgprs(6);
    let (root_block, bindings) = root();
    let check_refused = |w: Vec<u32>, label: &str| {
        let program = build(&w, false);
        match emit_mesh_root_with(
            &program,
            &io_of(&program),
            &root_block,
            &bindings,
            shape(),
            MeshOptions::default(),
            &widths,
        ) {
            Err(ShaderError::Unsupported { what, .. }) => {
                assert_eq!(what, "undefined input register", "{label}");
            }
            other => {
                panic!("{label}: expected Unsupported(undefined input register), got {other:?}")
            }
        }
    };

    // 1. `s_mov_b64 s[12:13], exec; s_mov_b32 s14, s13; s_mov_b32 exec_lo, s14`
    let mut mov_hi = vec![
        sop1(3, M0, 2),
        sendmsg(9),
        sop1(4, 12, EXEC_LO), // s_mov_b64 s[12:13], exec
        sop1(3, 14, 13),      // s_mov_b32 s14, s13 (high half == 0)
        sop1(3, EXEC_LO, 14), // s_mov_b32 exec_lo, s14
        vop1(1, 5, 242),      // v_mov_b32 v5, 1.0 (under all-false exec!)
        sop1(4, EXEC_LO, 12), // s_mov_b64 exec, s[12:13]
        vop1(6, 6, 256 + 5),  // v_cvt_f32_u32 v6, v5 (reads OpUndef v5)
    ];
    mov_hi.extend(exp_inst(12, 0xF, [6, 6, 6, 6], false));
    mov_hi.push(S_ENDPGM);
    check_refused(mov_hi, "s_mov_b64 high half");

    // 2. `s_and_saveexec_b64 s[12:13], vcc; s_mov_b32 s14, s13; s_mov_b32 exec_lo, s14`
    let mut save_hi = vec![
        sop1(3, M0, 2),
        sendmsg(9),
        sop1(0x24, 12, 106),  // s_and_saveexec_b64 s[12:13], vcc
        sop1(3, 14, 13),      // s_mov_b32 s14, s13 (high half == 0)
        sop1(3, EXEC_LO, 14), // s_mov_b32 exec_lo, s14
        vop1(1, 5, 242),      // v_mov_b32 v5, 1.0
        sop1(4, EXEC_LO, 12), // s_mov_b64 exec, s[12:13]
        vop1(6, 6, 256 + 5),  // v_cvt_f32_u32 v6, v5
    ];
    save_hi.extend(exp_inst(12, 0xF, [6, 6, 6, 6], false));
    save_hi.push(S_ENDPGM);
    check_refused(save_hi, "s_and_saveexec_b64 high half");

    // 3. `s_mov_b32 s14, exec_hi; s_mov_b32 exec_lo, s14`
    let mut exec_hi_copy = vec![
        sop1(3, M0, 2),
        sendmsg(9),
        sop1(4, 12, EXEC_LO),     // s_mov_b64 s[12:13], exec
        sop1(3, 14, EXEC_LO + 1), // s_mov_b32 s14, exec_hi
        sop1(3, EXEC_LO, 14),     // s_mov_b32 exec_lo, s14
        vop1(1, 5, 242),          // v_mov_b32 v5, 1.0
        sop1(4, EXEC_LO, 12),     // s_mov_b64 exec, s[12:13]
        vop1(6, 6, 256 + 5),      // v_cvt_f32_u32 v6, v5
    ];
    exec_hi_copy.extend(exp_inst(12, 0xF, [6, 6, 6, 6], false));
    exec_hi_copy.push(S_ENDPGM);
    check_refused(exec_hi_copy, "exec_hi copy");
}

#[test]
fn a_mesh_read_of_an_undeclared_group_vgpr_is_refused() {
    // #351: the group test's program reads v5 (v_cvt_f32_u32 v6, v5). Without
    // declaring v5 the mesh group input, the read is refused by name.
    let mut w = vec![sop1(3, M0, 2), sendmsg(9), vop1(6, 6, 256 + 5)];
    w.extend(exp_inst(12, 0xF, [6, 6, 6, 6], false));
    w.push(S_ENDPGM);
    let widths = ParamWidths::default().with_hardware_vgprs(6);
    let program = build(&w, false);
    let (root_block, bindings) = root();
    match emit_mesh_root_with(
        &program,
        &io_of(&program),
        &root_block,
        &bindings,
        shape(),
        MeshOptions::default(),
        &widths,
    ) {
        Err(ShaderError::Unsupported { what, .. }) => {
            assert_eq!(what, "undefined input register")
        }
        other => panic!("expected Unsupported(undefined input register), got {other:?}"),
    }
    // Declared, it translates and carries the flattened group value, as in
    // `the_group_id_is_the_flattened_workgroup_id_times_the_group_size`.
    let mut io = io_of(&program);
    io.inputs
        .push((input_of(&program, Reg::V(5)), Input::MeshGroup));
    let module = emit_mesh_root_with(
        &program,
        &io,
        &root_block,
        &bindings,
        shape(),
        MeshOptions::default(),
        &widths,
    )
    .expect("declared v5");
    dump_module("mesh_undefined_input_declared", &module.words);
    let out = run(
        &module,
        m0(2, 0),
        &[(11, 26, [2, 1, 0, 0]), (11, 24, [4, 3, 1, 0])],
    );
    assert_eq!(positions(&out)[0], f(((2 + 4) * 32) as f32));
}

#[test]
fn the_wave_index_field_of_s3_reads_zero() {
    // s_bfe_u32 s4, s3, 0x40018 (bits 27:24) ; v_mov_b32 v7, s4 ; the value is
    // exported as position x.
    let mut w = vec![
        sop2_bfe(4, 3),
        0x0004_0018,
        sop1(3, M0, 2),
        sendmsg(9),
        vop1(1, 7, 4),
        vop1(6, 7, 256 + 7),
    ];
    w.extend(exp_inst(12, 0xF, [7, 7, 7, 7], false));
    w.push(S_ENDPGM);
    let program = build(&w, false);
    let mut io = io_of(&program);
    io.inputs
        .push((input_of(&program, Reg::S(3)), Input::MergedWaveInfo));
    let module = emit(&program, &io, "mesh_wave_info", MeshOptions::default());
    let out = run(&module, m0(2, 0), &[]);
    assert_eq!(&positions(&out)[..8], [f(0.0); 8]);
}

/// `s_bfe_u32 s<d>, s<a>, literal` (SOP2 opcode 0x27 with the literal source).
const fn sop2_bfe(sdst: u32, ssrc0: u32) -> u32 {
    0x8000_0000 | (0x27 << 23) | (sdst << 16) | (255 << 8) | ssrc0
}

fn input_of(program: &Program, reg: Reg) -> Value {
    program
        .inputs
        .iter()
        .find(|(r, _)| *r == reg)
        .map(|(_, v)| *v)
        .unwrap_or_else(|| panic!("missing program input {reg:?}"))
}

#[test]
fn shape_and_program_refusals_are_named() {
    let ok = triangle_words();
    let io = |p: &Program| io_of(p);
    let with = |f: &dyn Fn(&mut MeshShape)| {
        let mut s = shape();
        f(&mut s);
        s
    };
    assert_eq!(
        refuse(&ok, io, with(&|s| s.topology = MeshTopology::Lines)),
        "mesh output topology"
    );
    assert_eq!(
        refuse(&ok, io, with(&|s| s.topology = MeshTopology::Points)),
        "mesh output topology"
    );
    assert_eq!(
        refuse(&ok, io, with(&|s| s.group_size = 0)),
        "mesh group size"
    );
    assert_eq!(
        refuse(&ok, io, with(&|s| s.group_size = 257)),
        "mesh group size"
    );
    assert_eq!(
        refuse(&ok, io, with(&|s| s.max_vertices = 0)),
        "mesh output counts"
    );
    assert_eq!(
        refuse(&ok, io, with(&|s| s.max_primitives = 257)),
        "mesh output counts"
    );
    // A group of two waves needs S8b's join form: an unconditional send is
    // refused (each sending wave would carry its own counts).
    assert_eq!(
        refuse(&ok, io, with(&|s| s.group_size = 64)),
        "mesh alloc request placement"
    );

    // A per-primitive attribute row.
    let per_primitive = |p: &Program| {
        let mut io = io_of(p);
        io.exports.push(crate::io::Export {
            site: (0, 0),
            target: Target::PrimitiveParam {
                usage: Usage::Generic,
                row: 0,
            },
            values: [None; 4],
            compressed: false,
            done: false,
        });
        io
    };
    assert_eq!(
        refuse(&ok, per_primitive, shape()),
        "mesh per-primitive attribute"
    );

    // No allocation request, a second one, and one with a different message.
    let mut no_send = vec![sop1(3, M0, 2)];
    no_send.extend(exp_inst(12, 0xF, [2, 3, 4, 8], false));
    no_send.push(S_ENDPGM);
    assert_eq!(refuse(&no_send, io, shape()), "mesh alloc request missing");
    let mut twice = prologue();
    twice.push(sendmsg(9));
    twice.push(S_ENDPGM);
    assert_eq!(refuse(&twice, io, shape()), "mesh alloc request twice");
    let mut other = vec![sop1(3, M0, 2), sendmsg(2), S_ENDPGM];
    assert_eq!(refuse(&other, io, shape()), "mesh message");
    other[1] = 0xBF91_0009; // s_sendmsghalt
    assert_eq!(refuse(&other, io, shape()), "mesh message");

    // An export before the request.
    let mut early = vec![sop1(3, M0, 2)];
    early.extend(exp_inst(12, 0xF, [2, 3, 4, 8], false));
    early.push(sendmsg(9));
    early.push(S_ENDPGM);
    assert_eq!(
        refuse(&early, io, shape()),
        "mesh export before alloc request"
    );

    // An export target a mesh program does not have, and a compressed export.
    let mut bad_target = prologue();
    bad_target.extend(exp_inst(0, 0xF, [2, 3, 4, 8], false));
    bad_target.push(S_ENDPGM);
    assert_eq!(refuse(&bad_target, io, shape()), "mesh export target");
    let mut compressed = prologue();
    compressed.extend(exp_inst(32, 0x3, [2, 3, 0, 0], true));
    compressed.push(S_ENDPGM);
    assert_eq!(refuse(&compressed, io, shape()), "mesh compressed export");
    let mut wide_prim = prologue();
    wide_prim.extend(exp_inst(20, 0x3, [14, 14, 0, 0], false));
    wide_prim.push(S_ENDPGM);
    assert_eq!(refuse(&wide_prim, io, shape()), "mesh export target");

    // An LDS access with no allocation in the container (S8d lowers LDS and
    // the barrier; their cases are at the end of this file).
    let lds = [
        sop1(3, M0, 2),
        sendmsg(9),
        0xD8D8_0000,
        0x0000_0001,
        S_ENDPGM,
    ];
    assert_eq!(refuse(&lds, io, shape()), "lds size");

    // The wave info register is only read through a bit-field extract of
    // bits 27:24 (or a mask of exactly those bits).
    let wave_info = [
        sop2_bfe(4, 3),
        0x0008_0010,
        sop1(3, M0, 2),
        sendmsg(9),
        S_ENDPGM,
    ];
    let wave_io = |p: &Program| {
        let mut io = io_of(p);
        io.inputs
            .push((input_of(p, Reg::S(3)), Input::MergedWaveInfo));
        io
    };
    assert_eq!(refuse(&wave_info, wave_io, shape()), "mesh wave info field");
    // A conditional overwrite of s3 merges the raw register through a phi,
    // which the direct-read check cannot see.
    let through_a_phi = [
        sop1(3, M0, 2),
        sendmsg(9),
        0xBF07_8002,     // s_cmp_lg_u32 s2, 0
        0xBF85_0001,     // s_cbranch_scc1 over the overwrite
        sop1(3, 3, 128), // s_mov_b32 s3, 0
        vop1(1, 7, 3),   // v_mov_b32 v7, s3
        S_ENDPGM,
    ];
    assert_eq!(
        refuse(&through_a_phi, wave_io, shape()),
        "mesh wave info field"
    );
}

#[test]
fn other_stages_do_not_take_mesh_inputs() {
    // `MeshGroup` outside a mesh module is an unsupported input.
    let words = [vop1(6, 6, 256 + 5), S_ENDPGM];
    let program = build(&words, false);
    let mut io = io_of(&program);
    io.inputs
        .push((input_of(&program, Reg::V(5)), Input::MeshGroup));
    let root = RootBlock::layout(&[RootShape::Constants(1)], false).expect("root");
    let err = emit_vertex_root(&program, &io, &root, &[], VertexOptions::default())
        .expect_err("vertex stage");
    assert!(matches!(err, ShaderError::Unsupported { .. }), "{err:?}");
}

/// `gantry-host`'s `gfxstage --mesh` program (`bin/gfxstage/mesh.rs`), word
/// for word: a six-vertex zig-zag strip of four triangles, with a lane whose
/// primitive carries bit 31 (`s1`) and a lane that exports no primitive (`s2`).
fn demo_words() -> Vec<u32> {
    let mut w = vec![
        sop1(3, M0, 0),
        sendmsg(9),
        0xD765_0001,
        0x0001_00C1,
        vop1(6, 2, 257),
        vop2(8, 2, 255, 2),
        0.4f32.to_bits(),
        vop2(3, 2, 243, 2),
        vop2(27, 3, 129, 1),
        vop1(6, 3, 259),
        vop2(8, 3, 255, 3),
        1.5f32.to_bits(),
        vop2(3, 3, 255, 3),
        (-0.75f32).to_bits(),
        vop1(1, 4, 128),
        vop1(1, 8, 242),
        vop1(6, 6, 257),
        vop2(8, 6, 255, 6),
        0.2f32.to_bits(),
    ];
    w.extend(exp_inst(12, 0xF, [2, 3, 4, 8], false));
    w.extend(exp_inst(32, 0xF, [6, 4, 4, 8], false));
    w.extend([
        vop2(37, 9, 129, 1),
        vop2(26, 10, 138, 9),
        vop2(37, 11, 130, 1),
        vop2(26, 12, 148, 11),
        vop2(28, 13, 256 + 1, 10),
        vop2(28, 14, 256 + 13, 12),
        vopc(0x82, 1, 1),
        vop1(1, 16, 255),
        0x8000_0000,
        vop2(1, 15, 128, 16),
        vop2(28, 14, 256 + 14, 15),
        vopc(0xD5, 2, 1),
    ]);
    w.extend(exp_inst(20, 0x1, [14, 0, 0, 0], false));
    w.push(S_ENDPGM);
    w
}

#[test]
fn the_demo_program_matches_a_model_of_the_strip() {
    const NONE: u32 = u32::MAX;
    let program = build(&demo_words(), false);
    let root = RootBlock::layout(&[RootShape::Constants(3)], false).expect("root");
    let binding = |dword| SgprBinding::Constant { field: 0, dword };
    let bindings = [(0, binding(0)), (1, binding(1)), (2, binding(2))];
    let shape = MeshShape {
        group_size: 32,
        max_vertices: 6,
        max_primitives: 4,
        topology: MeshTopology::Triangles,
        lds_bytes: 0,
    };
    let module = emit_mesh_root(
        &program,
        &io_of(&program),
        &root,
        &bindings,
        shape,
        MeshOptions { flip_y: true },
    )
    .expect("emit");
    dump_module("mesh_demo", &module.words);
    // (V, P, cull lane, skip lane)
    for (v, p, cull, skip) in [
        (6, 4, NONE, NONE),
        (0, 4, NONE, NONE),
        (6, 4, 2, NONE),
        (5, 4, NONE, NONE),
        (6, 4, NONE, 1),
        (6, 2, NONE, NONE),
        (100, 99, NONE, NONE),
    ] {
        let mut memory = std::collections::BTreeMap::new();
        let out =
            eval_spirv_stage_wave(&module.words, &[m0(v, p), cull, skip], 32, &mut memory, &[]);
        let (vv, pp) = (v.min(6), p.min(4));
        let (vv, pp) = if vv == 0 { (0, 0) } else { (vv, pp) };
        assert_eq!(counts(&out), (vv, pp), "V {v} P {p}");
        // The strip, from the RFC's rules: vertex n is `(0.4 n - 1, +-0.75)`
        // with Y negated (flip_y); parameter 0 is `(0.2 n, 0, 0, 1)`.
        for n in 0..6usize {
            let written = (n as u32) < vv;
            let y = if n % 2 == 1 { 0.75f32 } else { -0.75 };
            let pos = if written {
                [f(0.4 * n as f32 - 1.0), f(-y), f(0.0), f(1.0)]
            } else {
                [0; 4]
            };
            let col = if written {
                [f(0.2 * n as f32), 0, 0, f(1.0)]
            } else {
                [0; 4]
            };
            assert_eq!(&positions(&out)[4 * n..4 * n + 4], pos, "vertex {n}");
            assert_eq!(&out[&(30, 0)][4 * n..4 * n + 4], col, "colour {n}");
        }
        for t in 0..4usize {
            let exported = (t as u32) < pp && t as u32 != skip;
            let culled_by_index = t as u32 + 2 >= vv;
            let idx = if (t as u32) >= pp || !exported || t as u32 == cull || culled_by_index {
                [0; 3]
            } else {
                [t as u32, t as u32 + 1, t as u32 + 2]
            };
            assert_eq!(
                &indices(&out)[3 * t..3 * t + 3],
                idx,
                "V {v} P {p} slot {t}"
            );
        }
    }
}

#[test]
fn the_remaining_refusals_are_named() {
    let io = |p: &Program| io_of(p);
    // The request must be in the entry block: here it sits behind a branch.
    let behind_a_branch = [
        sop1(3, M0, 2),
        0xBF07_8002, // s_cmp_lg_u32 s2, 0
        0xBF85_0001, // s_cbranch_scc1 over the send
        sendmsg(9),
        S_ENDPGM,
    ];
    assert_eq!(
        refuse(&behind_a_branch, io, shape()),
        "mesh alloc request placement"
    );

    // M0 must be defined at the request.
    let no_m0 = [sendmsg(9), S_ENDPGM];
    assert_eq!(refuse(&no_m0, io, shape()), "m0 is not defined");

    // The other entry points do not take the mesh stage, and a mesh input is
    // refused by name outside a mesh module.
    let program = program(vec![empty_block(0, Exit::End)]);
    let refused = |r: Result<SpirvModule, ShaderError>| match r {
        Err(ShaderError::Unsupported { what, .. }) => what,
        other => panic!("expected a refusal, got {:?}", other.map(|m| m.words.len())),
    };
    assert_eq!(
        refused(super::super::emit(&program, Stage::Mesh)),
        "mesh stage"
    );
    assert_eq!(
        refused(super::super::emit_io(
            &program,
            &io_of(&program),
            Stage::Mesh
        )),
        "mesh stage"
    );
    let words = [vop1(6, 6, 256 + 5), S_ENDPGM];
    let program = build(&words, false);
    let mut mesh_input = io_of(&program);
    mesh_input
        .inputs
        .push((input_of(&program, Reg::V(5)), Input::MeshGroup));
    let root = RootBlock::layout(&[RootShape::Constants(1)], false).expect("root");
    assert_eq!(
        refused(emit_vertex_root(
            &program,
            &mesh_input,
            &root,
            &[],
            VertexOptions::default()
        )),
        "mesh input in non-mesh stage"
    );
}

#[test]
fn a_wave64_group_numbers_its_lanes_through_both_mbcnt_halves() {
    // v_mbcnt_lo v1, -1, 0 ; v_mbcnt_hi v1, -1, v1 ; v_cvt_f32_u32 v2, v1 ;
    // exp pos0 v2, v3, v4, v8 with V' = 64: lane n writes vertex n.
    let mut w = vec![sop1(3, M0, 2), sendmsg(9)];
    w.extend(mbcnt_lo(1, ALL_ONES));
    w.extend([0xD766_0001, (257 << 9) | 193]);
    w.extend([
        vop1(6, 2, 256 + 1),
        vop1(1, 3, 128),
        vop1(1, 4, 128),
        vop1(1, 8, 242),
    ]);
    w.extend(exp_inst(12, 0xF, [2, 3, 4, 8], false));
    w.push(S_ENDPGM);
    let program = build(&w, true);
    let wide = MeshShape {
        group_size: 64,
        max_vertices: 64,
        max_primitives: 4,
        topology: MeshTopology::Triangles,
        lds_bytes: 0,
    };
    let (root, bindings) = root();
    let module = emit_mesh_root(
        &program,
        &io_of(&program),
        &root,
        &bindings,
        wide,
        MeshOptions::default(),
    )
    .expect("wave64 mesh");
    dump_module("mesh_wave64", &module.words);
    let mut memory = std::collections::BTreeMap::new();
    let out = eval_spirv_stage_wave(&module.words, &[m0(64, 0)], 64, &mut memory, &[]);
    assert_eq!(counts(&out), (64, 0));
    for n in 0..64usize {
        let vertex = &positions(&out)[4 * n..4 * n + 4];
        assert_eq!(vertex, [f(n as f32), f(0.0), f(0.0), f(1.0)], "vertex {n}");
    }
    // A group of two wave64s needs the join form: an unconditional send is
    // refused by its placement.
    let mut over = wide;
    over.group_size = 128;
    let refused = emit_mesh_root(
        &program,
        &io_of(&program),
        &root,
        &bindings,
        over,
        MeshOptions::default(),
    );
    assert!(matches!(
        refused,
        Err(ShaderError::Unsupported {
            what: "mesh alloc request placement",
            ..
        })
    ));
}

// ---------------------------------------------------------------------------
// RFC 0014 S8b: a group of several waves, the join form of section 5.4.
// ---------------------------------------------------------------------------

/// Every `Output` word starts as this, so a slot no invocation writes is
/// distinguishable from one written with zero.
const POISON: u32 = 0xDEAD_BEEF;

const fn sopc(op: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0
}

const S_CBRANCH_SCC0: u32 = 0xBF84_0000;
const S_CBRANCH_SCC1: u32 = 0xBF85_0000;

/// `s_bfe_u32 s4, s3, 0x40018` (the wave index) ; `s_cmp_<op> s4, c` ; the
/// branch over the two-dword send.
fn guard(compare: u32, c: u32, branch: u32) -> Vec<u32> {
    vec![
        sop2_bfe(4, 3),
        0x0004_0018,
        sopc(compare, 4, 128 + c),
        branch | 2,
    ]
}

const S_CMP_EQ_U32: u32 = 6;
const S_CMP_LG_U32: u32 = 7;
const S_CMP_LT_U32: u32 = 10;

/// The send: `s_mov_b32 m0, s2 ; s_sendmsg 9`.
fn send() -> Vec<u32> {
    vec![sop1(3, M0, 2), sendmsg(9)]
}

/// The thread index `wave_index * W + lane` in v1, from `lane` (the
/// `v_mbcnt` pair) and a wave index in s4 that `s4_to_base` turns into `wave * W`.
fn thread_index(wave64: bool, s4_to_base: &[u32]) -> Vec<u32> {
    let mut w = Vec::new();
    w.extend(mbcnt_lo(1, ALL_ONES));
    if wave64 {
        w.extend([0xD766_0001, (257 << 9) | 193]); // v_mbcnt_hi_u32_b32 v1, -1, v1
    }
    w.push(vop1(1, 17, 4)); // v_mov_b32 v17, s4
    w.extend_from_slice(s4_to_base);
    w.push(vop2(37, 1, 256 + 17, 1)); // v_add_nc_u32 v1, v17, v1
    w
}

/// `s4` holds the wave index: `v17 <<= log2 W`.
fn wave_index_in_s4(wave64: bool) -> [u32; 1] {
    [vop2(26, 17, 128 + if wave64 { 6 } else { 5 }, 17)] // v_lshlrev_b32 v17, log2 W, v17
}

/// The values every lane exports once v1 is its thread index: vertex `n` at
/// `(n, 2, 0, 1)` and primitive `n` as `(n, n + 1, n + 2)`.
fn lane_exports() -> Vec<u32> {
    let mut w = vec![
        vop1(6, 2, 256 + 1),
        vop1(1, 3, 244),
        vop1(1, 4, 128),
        vop1(1, 8, 242),
        vop2(37, 9, 129, 1),
        vop2(26, 10, 138, 9),
        vop2(37, 11, 130, 1),
        vop2(26, 12, 148, 11),
        vop2(28, 13, 256 + 1, 10),
        vop2(28, 14, 256 + 13, 12),
    ];
    exports(&mut w);
    w.push(S_ENDPGM);
    w
}

fn join_words(wave64: bool, guard: Vec<u32>) -> Vec<u32> {
    let mut w = guard;
    w.extend(send());
    w.extend(thread_index(wave64, &wave_index_in_s4(wave64)));
    w.extend(lane_exports());
    w
}

fn group_shape(group_size: u32, max_vertices: u32, max_primitives: u32) -> MeshShape {
    MeshShape {
        group_size,
        max_vertices,
        max_primitives,
        topology: MeshTopology::Triangles,
        lds_bytes: 0,
    }
}

fn emit_group(
    words: &[u32],
    wave64: bool,
    io: impl FnOnce(&Program) -> Io,
    shape: MeshShape,
    tag: &str,
) -> SpirvModule {
    let program = build(words, wave64);
    let (root, bindings) = root();
    let module = emit_mesh_root(
        &program,
        &io(&program),
        &root,
        &bindings,
        shape,
        MeshOptions::default(),
    )
    .expect("mesh emit");
    dump_module(tag, &module.words);
    module
}

/// The container's metadata for a program that reads the wave info register.
fn io_of_wave(p: &Program) -> Io {
    let mut io = io_of(p);
    if let Some((_, value)) = p.inputs.iter().find(|(r, _)| *r == Reg::S(3)) {
        io.inputs.push((*value, Input::MergedWaveInfo));
    }
    io
}

fn run_group(module: &SpirvModule, lanes: usize, m0_value: u32) -> Outputs {
    eval_mesh_group(&module.words, &[m0_value], lanes, &[], POISON)
}

/// RFC 0014 sections 5.4 to 5.6 for the group program above: vertex `n` is
/// written when `n < V'` and a lane runs it, primitive `n` is written below
/// `P'` (culled to `(0, 0, 0)` when its highest index is at or past `V'`, or
/// no lane runs it), and every other word is still the poison.
fn group_model(v: u32, p: u32, shape: MeshShape, lanes: u32) -> (Vec<u32>, Vec<u32>) {
    let v = v.min(shape.max_vertices);
    let p = if v == 0 {
        0
    } else {
        p.min(shape.max_primitives)
    };
    let mut positions = vec![POISON; shape.max_vertices as usize * 4];
    for n in 0..v as usize {
        if n < lanes as usize {
            positions[n * 4..n * 4 + 4].copy_from_slice(&[f(n as f32), f(2.0), f(0.0), f(1.0)]);
        } else {
            positions[n * 4..n * 4 + 4].copy_from_slice(&[f(0.0), f(0.0), f(0.0), f(1.0)]);
        }
    }
    let mut indices = vec![POISON; shape.max_primitives as usize * 3];
    for slot in 0..p {
        let tri = if slot < lanes && slot + 2 < v {
            [slot, slot + 1, slot + 2]
        } else {
            [0; 3]
        };
        indices[slot as usize * 3..slot as usize * 3 + 3].copy_from_slice(&tri);
    }
    (positions, indices)
}

fn check_group(out: &Outputs, v: u32, p: u32, shape: MeshShape, lanes: u32, what: &str) {
    let (pos, idx) = group_model(v, p, shape, lanes);
    let v_want = v.min(shape.max_vertices);
    let p_want = if v_want == 0 {
        0
    } else {
        p.min(shape.max_primitives)
    };
    assert_eq!(counts(out), (v_want, p_want), "{what}: counts");
    assert_eq!(positions(out), pos, "{what}: positions");
    assert_eq!(indices(out), idx, "{what}: indices");
}

/// The structure that is the invariant (section 5.4): one `OpControlBarrier`
/// and one `OpSetMeshOutputsEXT`, the barrier first.
fn barrier_then_set_outputs(words: &[u32]) {
    let (mut barriers, mut sets) = (Vec::new(), Vec::new());
    let mut at = 5;
    while at < words.len() {
        let (op, count) = (words[at] & 0xFFFF, (words[at] >> 16) as usize);
        match op {
            224 => barriers.push(at),
            5295 => sets.push(at),
            _ => {}
        }
        at += count;
    }
    assert_eq!(barriers.len(), 1, "one OpControlBarrier");
    assert_eq!(sets.len(), 1, "one OpSetMeshOutputsEXT");
    assert!(barriers[0] < sets[0], "the barrier comes first");
}

const REQUESTS: [(u32, u32); 8] = [
    (128, 128),
    (128, 126),
    (100, 128),
    (70, 60),
    (65, 3),
    (1, 1),
    (0, 9),
    (5000, 5000),
];

#[test]
fn two_wave64s_join_on_the_published_counts_whichever_wave_sends() {
    let shape = group_shape(128, 128, 128);
    for sending_wave in [0, 1] {
        let words = join_words(true, guard(S_CMP_EQ_U32, sending_wave, S_CBRANCH_SCC0));
        let module = emit_group(
            &words,
            true,
            io_of_wave,
            shape,
            &format!("mesh_two_waves_{sending_wave}"),
        );
        barrier_then_set_outputs(&module.words);
        // Lanes 64 to 127 (the second wave) export vertices and primitives; the
        // publisher is the sending wave's lane 0, never thread zero.
        for (v, p) in REQUESTS {
            let out = run_group(&module, 128, m0(v, p));
            let what = format!("wave {sending_wave} V {v} P {p}");
            check_group(&out, v, p, shape, 128, &what);
        }
    }
}

#[test]
fn four_wave32s_join_whichever_wave_sends() {
    let shape = group_shape(128, 128, 128);
    for sending_wave in 0..4 {
        let words = join_words(false, guard(S_CMP_EQ_U32, sending_wave, S_CBRANCH_SCC0));
        let module = emit_group(
            &words,
            false,
            io_of_wave,
            shape,
            &format!("mesh_four_waves_{sending_wave}"),
        );
        barrier_then_set_outputs(&module.words);
        for (v, p) in [(128, 128), (97, 95), (33, 31), (31, 31)] {
            let out = run_group(&module, 128, m0(v, p));
            let what = format!("wave {sending_wave} V {v} P {p}");
            check_group(&out, v, p, shape, 128, &what);
        }
    }
}

#[test]
fn a_partial_last_wave_keeps_the_thread_index() {
    // 96 lanes of wave64: wave 0 has 64 lanes and wave 1 has 32.
    let shape = group_shape(96, 128, 128);
    let words = join_words(true, guard(S_CMP_EQ_U32, 1, S_CBRANCH_SCC0));
    let module = emit_group(&words, true, io_of_wave, shape, "mesh_partial_wave");
    let out = run_group(&module, 96, m0(128, 128));
    check_group(&out, 128, 128, shape, 96, "96 lanes");
}

#[test]
fn the_guard_may_be_written_either_way_round_or_as_a_mask() {
    let shape = group_shape(128, 128, 128);
    // `s_cmp_lg_u32` with `s_cbranch_scc1` over the send: taken when the wave
    // is not `c`, so the send is reached exactly when it is.
    let words = join_words(true, guard(S_CMP_LG_U32, 1, S_CBRANCH_SCC1));
    let module = emit_group(&words, true, io_of_wave, shape, "mesh_guard_lg");
    let out = run_group(&module, 128, m0(100, 90));
    check_group(&out, 100, 90, shape, 128, "lg/scc1");

    // The wave index isolated by a mask of bits 27:24 and compared with `c << 24`;
    // s4 then holds `wave << 24`, shifted back by `24 - log2 W` for the base.
    let mut words = vec![
        0x8000_0000 | (0x0E << 23) | (4 << 16) | (255 << 8) | 3, // s_and_b32 s4, s3, lit
        0x0F00_0000,
        sopc(S_CMP_EQ_U32, 4, 255),
        1 << 24,
        S_CBRANCH_SCC0 | 2,
    ];
    words.extend(send());
    // v_lshrrev_b32 v17, 18, v17 (24 - 6).
    words.extend(thread_index(true, &[vop2(22, 17, 128 + 18, 17)]));
    words.extend(lane_exports());
    let module = emit_group(&words, true, io_of_wave, shape, "mesh_guard_mask");
    let out = run_group(&module, 128, m0(128, 128));
    check_group(&out, 128, 128, shape, 128, "mask");
}

/// The lane index and exports of a program of one wave, without a wave index.
fn one_wave_words(wave64: bool) -> Vec<u32> {
    let mut w = send();
    w.extend(mbcnt_lo(1, ALL_ONES));
    if wave64 {
        w.extend([0xD766_0001, (257 << 9) | 193]);
    }
    w.extend(lane_exports());
    w
}

#[test]
fn a_group_of_one_wave_allocating_more_primitives_than_it_has_lanes_culls_the_rest() {
    // 64 lanes with Pmax 128: the strided initialisation covers the slots 64 to
    // 127, which no lane exports and which must read as (0, 0, 0). (The same
    // for 32 lanes and 128 slots.)
    for (wave64, lanes) in [(true, 64u32), (false, 32)] {
        let shape = group_shape(lanes, 128, 128);
        let words = one_wave_words(wave64);
        let module = emit_group(
            &words,
            wave64,
            io_of,
            shape,
            &format!("mesh_more_slots_{lanes}"),
        );
        let out = run_group(&module, lanes as usize, m0(128, 128));
        check_group(&out, 128, 128, shape, lanes, &format!("{lanes} lanes"));
        let idx = indices(&out);
        assert!(idx[lanes as usize * 3..].iter().all(|&w| w == 0));
    }
}

#[test]
fn a_group_of_several_waves_allocating_more_primitives_than_it_has_lanes_culls_the_rest() {
    // 96 lanes of wave32 (three waves), Pmax 128: slots 96 to 127 read culled.
    let shape = group_shape(96, 128, 128);
    let words = join_words(false, guard(S_CMP_EQ_U32, 2, S_CBRANCH_SCC0));
    let module = emit_group(&words, false, io_of_wave, shape, "mesh_three_waves");
    let out = run_group(&module, 96, m0(128, 128));
    check_group(&out, 128, 128, shape, 96, "96 lanes of wave32");
    assert!(indices(&out)[96 * 3..].iter().all(|&w| w == 0));
}

#[test]
fn a_multi_wave_send_that_is_not_one_equality_is_refused_by_its_placement() {
    let shape = group_shape(128, 128, 128);
    let refuse = |words: Vec<u32>, wave64: bool| {
        let program = build(&words, wave64);
        let (root, bindings) = root();
        match emit_mesh_root(
            &program,
            &io_of_wave(&program),
            &root,
            &bindings,
            shape,
            MeshOptions::default(),
        ) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            other => panic!("expected a refusal, got {:?}", other.map(|m| m.words.len())),
        }
    };
    let tail = |wave64| {
        let mut t = thread_index(wave64, &wave_index_in_s4(wave64));
        t.extend(lane_exports());
        t
    };
    let join = |g: Vec<u32>, wave64| {
        let mut w = g;
        w.extend(send());
        w.extend(tail(wave64));
        w
    };
    // Unconditional (a program that reads no wave index at all).
    let mut unconditional = send();
    unconditional.extend(one_wave_words(true)[2..].iter());
    assert_eq!(refuse(unconditional, true), "mesh alloc request placement");
    // A range: every wave below 1 sends (`s_cmp_lt_u32`).
    assert_eq!(
        refuse(join(guard(S_CMP_LT_U32, 1, S_CBRANCH_SCC0), true), true),
        "mesh alloc request placement"
    );
    // The inequality's polarity: skipped when the wave is `c`, so every other
    // wave sends.
    assert_eq!(
        refuse(join(guard(S_CMP_LG_U32, 1, S_CBRANCH_SCC0), true), true),
        "mesh alloc request placement"
    );
    assert_eq!(
        refuse(join(guard(S_CMP_EQ_U32, 1, S_CBRANCH_SCC1), true), true),
        "mesh alloc request placement"
    );
    // A wave number the group does not have (two waves: 0 and 1).
    assert_eq!(
        refuse(join(guard(S_CMP_EQ_U32, 2, S_CBRANCH_SCC0), true), true),
        "mesh alloc request placement"
    );
    // An export before the join: in the guard block and in the sending block.
    let mut in_guard = vec![sop2_bfe(4, 3), 0x0004_0018];
    in_guard.extend(exp_inst(12, 0xF, [2, 3, 4, 8], false));
    in_guard.extend([sopc(S_CMP_EQ_U32, 4, 128), S_CBRANCH_SCC0 | 2]);
    in_guard.extend(send());
    in_guard.extend(tail(true));
    assert_eq!(refuse(in_guard, true), "mesh export before alloc request");
    let mut in_send = guard(S_CMP_EQ_U32, 0, S_CBRANCH_SCC0);
    in_send[3] = S_CBRANCH_SCC0 | 4;
    in_send.extend(send());
    in_send.extend(exp_inst(
        20,
        0x1,
        [14, NO_EXPORT, NO_EXPORT, NO_EXPORT],
        false,
    ));
    in_send.extend(tail(true));
    assert_eq!(refuse(in_send, true), "mesh export before alloc request");
    // The wave index is not read from the wave info: s4 is an input here.
    let mut other = vec![sopc(S_CMP_EQ_U32, 4, 128), S_CBRANCH_SCC0 | 2];
    other.extend(send());
    other.extend(tail(true));
    assert_eq!(refuse(other, true), "mesh alloc request placement");
    // Two sends, whatever guards them.
    let mut twice = guard(S_CMP_EQ_U32, 0, S_CBRANCH_SCC0);
    twice.extend(send());
    twice.extend(send());
    twice.extend(tail(true));
    assert_eq!(refuse(twice, true), "mesh alloc request twice");
    // None.
    let mut none = guard(S_CMP_EQ_U32, 0, S_CBRANCH_SCC0);
    none[3] = S_CBRANCH_SCC0;
    none.extend(tail(true));
    assert_eq!(refuse(none, true), "mesh alloc request missing");
}

/// `gantry-host`'s `gfxstage --mesh` join program (`bin/gfxstage/mesh.rs`,
/// `join_words`), word for word: the strip of 128 vertices over two wave64s,
/// the allocation request under `wave_index == c`, root constants `s0 = M0`,
/// `s1` the lane whose primitive carries bit 31 and `s2` the silent lane.
fn demo_join_words(c: u32) -> Vec<u32> {
    let (step_x, step_c) = (2.0f32 / 127.0, 2.0f32 / 255.0);
    let mut w = vec![
        sop2_bfe(4, 3),
        0x0004_0018,
        sopc(S_CMP_EQ_U32, 4, 128 + c),
        S_CBRANCH_SCC0 | 2,
        sop1(3, M0, 0),
        sendmsg(9),
        0xD765_0001,
        0x0001_00C1,
        0xD766_0001,
        (257 << 9) | 193,
        vop1(1, 17, 4),
        vop2(26, 17, 134, 17),
        vop2(37, 1, 256 + 17, 1),
        vop1(6, 2, 257),
        vop2(8, 2, 255, 2),
        step_x.to_bits(),
        vop2(3, 2, 243, 2),
        vop2(27, 3, 129, 1),
        vop1(6, 3, 259),
        vop2(8, 3, 255, 3),
        1.5f32.to_bits(),
        vop2(3, 3, 255, 3),
        (-0.75f32).to_bits(),
        vop1(1, 4, 128),
        vop1(1, 8, 242),
        vop1(6, 6, 257),
        vop2(8, 6, 255, 6),
        step_c.to_bits(),
    ];
    w.extend(exp_inst(12, 0xF, [2, 3, 4, 8], false));
    w.extend(exp_inst(32, 0xF, [6, 4, 4, 8], false));
    w.extend([
        vop2(37, 9, 129, 1),
        vop2(26, 10, 138, 9),
        vop2(37, 11, 130, 1),
        vop2(26, 12, 148, 11),
        vop2(28, 13, 256 + 1, 10),
        vop2(28, 14, 256 + 13, 12),
        vopc(0x82, 1, 1),
        vop1(1, 16, 255),
        0x8000_0000,
        vop2(1, 15, 128, 16),
        vop2(28, 14, 256 + 14, 15),
        vopc(0xD5, 2, 1),
    ]);
    w.extend(exp_inst(20, 0x1, [14, 0, 0, 0], false));
    w.push(S_ENDPGM);
    w
}

#[test]
fn the_join_demo_program_matches_a_model_of_the_wide_strip() {
    const NONE: u32 = u32::MAX;
    let (step_x, step_c) = (2.0f32 / 127.0, 2.0f32 / 255.0);
    let root = RootBlock::layout(&[RootShape::Constants(3)], false).expect("root");
    let binding = |dword| SgprBinding::Constant { field: 0, dword };
    let bindings = [(0, binding(0)), (1, binding(1)), (2, binding(2))];
    let shape = group_shape(128, 128, 128);
    for c in [0, 1] {
        let program = build(&demo_join_words(c), true);
        let module = emit_mesh_root(
            &program,
            &io_of_wave(&program),
            &root,
            &bindings,
            shape,
            MeshOptions { flip_y: true },
        )
        .expect("emit");
        dump_module(&format!("mesh_join_demo_{c}"), &module.words);
        barrier_then_set_outputs(&module.words);
        // (V, P, cull lane, skip lane): the seven draws of the demo.
        for (v, p, cull, skip) in [
            (128, 128, NONE, NONE),
            (0, 128, NONE, NONE),
            (128, 128, 100, NONE),
            (128, 128, NONE, 70),
            (100, 128, NONE, NONE),
            (128, 60, NONE, NONE),
            (3000, 3000, NONE, NONE),
        ] {
            let out = eval_mesh_group(&module.words, &[m0(v, p), cull, skip], 128, &[], POISON);
            let vv = v.min(128);
            let pp = if vv == 0 { 0 } else { p.min(128) };
            assert_eq!(counts(&out), (vv, pp), "wave {c} V {v} P {p}");
            for n in 0..128usize {
                let (pos, col) = if (n as u32) < vv {
                    let y = if n % 2 == 1 { 0.75f32 } else { -0.75 };
                    (
                        [f(step_x * n as f32 - 1.0), f(-y), f(0.0), f(1.0)],
                        [f(step_c * n as f32), 0, 0, f(1.0)],
                    )
                } else {
                    ([POISON; 4], [POISON; 4])
                };
                assert_eq!(&positions(&out)[4 * n..4 * n + 4], pos, "vertex {n}");
                assert_eq!(&out[&(30, 0)][4 * n..4 * n + 4], col, "colour {n}");
            }
            for t in 0..128u32 {
                let at = &indices(&out)[3 * t as usize..3 * t as usize + 3];
                if t >= pp {
                    assert_eq!(at, [POISON; 3], "wave {c} slot {t} past P'");
                } else if t == cull || t == skip || t + 2 >= vv {
                    assert_eq!(at, [0; 3], "wave {c} V {v} slot {t}");
                } else {
                    assert_eq!(at, [t, t + 1, t + 2], "wave {c} V {v} slot {t}");
                }
            }
        }
    }
}

/// Two uniform tests on the root constant after the send that no lane's
/// result depends on: a short-circuit chain (the first test and the second
/// both branch to `Y`), which `cfg::plan` structures as a ladder starting at
/// the join block.
fn ladder_after_the_send() -> Vec<u32> {
    const S_BRANCH: u32 = 0xBF82_0000;
    vec![
        sopc(S_CMP_LG_U32, 2, 128),
        S_CBRANCH_SCC0 | 4,
        sopc(S_CMP_EQ_U32, 2, 129),
        S_CBRANCH_SCC0 | 2,
        sop1(3, 6, 188), // X: s_mov_b32 s6, 60
        S_BRANCH | 1,
        sop1(3, 6, 198), // Y: s_mov_b32 s6, 70
    ]
}

#[test]
fn a_join_block_that_starts_a_cfg_ladder_still_barriers_and_sets_the_outputs() {
    let shape = group_shape(128, 128, 128);
    for sending_wave in [0, 1] {
        let mut words = guard(S_CMP_EQ_U32, sending_wave, S_CBRANCH_SCC0);
        words.extend(send());
        words.extend(ladder_after_the_send());
        words.extend(thread_index(true, &wave_index_in_s4(true)));
        words.extend(lane_exports());
        let program = build(&words, true);
        let plan = crate::cfg::plan(&program).expect("structured");
        assert!(
            plan.ladder_at.iter().any(Option::is_some),
            "the shape is planned as a ladder"
        );
        let module = emit_group(
            &words,
            true,
            io_of_wave,
            shape,
            &format!("mesh_join_ladder_{sending_wave}"),
        );
        barrier_then_set_outputs(&module.words);
        for (v, p) in REQUESTS {
            let out = run_group(&module, 128, m0(v, p));
            check_group(
                &out,
                v,
                p,
                shape,
                128,
                &format!("wave {sending_wave} V {v} P {p}"),
            );
        }
    }
}

// ---- RFC 0014 section 5.5 / RFC 0015 section 10.2: 16-bit parameter rows ----
//
// A compressed export, or a plain export of packed halves, to a row the caller
// declared a half row writes each enabled half widened exactly into the row's
// `Location` array. The model is the format's own widening
// (`half_export::widen`, written from sign, exponent and mantissa), applied
// per lane and per component.

use super::half_export::widen;

const fn vop2_literal(op: u32, vdst: u32, vsrc1: u32, literal: u32) -> [u32; 2] {
    [vop2(op, vdst, 255, vsrc1), literal]
}

/// Root constants `(m0, d0, d1)` in `s2`, `s3` and `s4`.
fn root3() -> (RootBlock, [(u8, SgprBinding); 3]) {
    let root = RootBlock::layout(&[RootShape::Constants(3)], false).expect("root");
    let binding = |dword| SgprBinding::Constant { field: 0, dword };
    (root, [(2, binding(0)), (3, binding(1)), (4, binding(2))])
}

fn emit_with(words: &[u32], widths: &ParamWidths, tag: &str) -> Result<SpirvModule, ShaderError> {
    let program = build(words, false);
    let io = io_of(&program);
    let (root, bindings) = root3();
    let module = emit_mesh_root_with(
        &program,
        &io,
        &root,
        &bindings,
        shape(),
        MeshOptions::default(),
        widths,
    )?;
    dump_module(tag, &module.words);
    Ok(module)
}

fn refuse_with(words: &[u32], widths: &ParamWidths) -> &'static str {
    match emit_with(words, widths, "mesh_half_refused") {
        Err(ShaderError::Unsupported { what, .. }) => what,
        other => panic!("expected a refusal, got {:?}", other.map(|m| m.words.len())),
    }
}

/// The `prologue()` (lane in `v1`), then lane `n`'s two dwords
/// `v20 = d0 + n` and `v21 = d1 + n` (`s3`, `s4`), then `exports`.
fn half_words(exports: &[[u32; 2]]) -> Vec<u32> {
    let mut w = prologue();
    w.extend([
        vop2(37, 20, 3, 1), // v_add_nc_u32 v20, s3, v1
        vop2(37, 21, 4, 1), // v_add_nc_u32 v21, s4, v1
    ]);
    for e in exports {
        w.extend(e);
    }
    w.push(S_ENDPGM);
    w
}

fn run3(module: &SpirvModule, m0_value: u32, d0: u32, d1: u32) -> Outputs {
    let mut memory = std::collections::BTreeMap::new();
    eval_spirv_stage_wave(&module.words, &[m0_value, d0, d1], 32, &mut memory, &[])
}

/// The four components lane `n` writes into a half row: the halves of
/// `d0 + n` then of `d1 + n`, widened.
fn half_row_of(d0: u32, d1: u32, n: u32) -> [u32; 4] {
    let (a, b) = (d0.wrapping_add(n), d1.wrapping_add(n));
    [
        widen(a & 0xFFFF),
        widen(a >> 16),
        widen(b & 0xFFFF),
        widen(b >> 16),
    ]
}

fn row_lane(out: &Outputs, location: u32, n: usize) -> [u32; 4] {
    out[&(30, location)][n * 4..n * 4 + 4].try_into().unwrap()
}

#[test]
fn compressed_and_packed_exports_widen_every_half_of_every_lane_exactly() {
    let widths = ParamWidths::with_half_rows([1, 2]);
    let words = half_words(&[
        exp_inst(12, 0xF, [2, 3, 4, 8], false),
        exp_inst(32, 0xF, [2, 3, 4, 8], false),
        exp_inst(33, 0xF, [20, 21, 0, 0], true),
        exp_inst(34, 0x3, [21, 20, 0, 0], false),
        exp_inst(20, 0x1, [14, NO_EXPORT, NO_EXPORT, NO_EXPORT], false),
    ]);
    let module = emit_with(&words, &widths, "mesh_half_rows").expect("emit");
    let v = VMAX as u32;
    // The named constants of RFC 0015 section 12.3, then a stride of f16
    // patterns in each of the four half positions (the second dword is the
    // first with its halves swapped and complemented).
    let mut cases = vec![
        (0x7BFF_0001, 0x03FF_FBFF),
        (0xFC00_7C00, 0x7E01_8000),
        (0x3C00_BC00, 0x3555_4000),
    ];
    // Eight lanes cover eight consecutive low halves per case; the stride, the
    // end of the range and the format's boundaries (zero, the subnormal and
    // normal edges, infinity, NaNs, either sign) cover the rest.
    let edges = [
        0x0000, 0x03FF, 0x0400, 0x7BFF, 0x7C00, 0x7C01, 0x7E00, 0x7FFF,
    ];
    let edges = edges.into_iter().flat_map(|h| [h, h | 0x8000]);
    for lo in (0..=0xFFFFu32)
        .step_by(61)
        .chain(0xFFF0..=0xFFFF)
        .chain(edges)
    {
        let hi = !lo & 0xFFFF;
        cases.push((lo | hi << 16, hi | lo << 16));
    }
    for (d0, d1) in cases {
        let out = run3(&module, m0(v, 1), d0, d1);
        for n in 0..VMAX {
            let [a, b, c, d] = half_row_of(d0, d1, n as u32);
            assert_eq!(
                row_lane(&out, 1, n),
                [a, b, c, d],
                "compressed {d0:#x} {d1:#x} lane {n}"
            );
            // The packed export names the dwords the other way round.
            let (x, y) = (d0.wrapping_add(n as u32), d1.wrapping_add(n as u32));
            let want = [
                widen(y & 0xFFFF),
                widen(y >> 16),
                widen(x & 0xFFFF),
                widen(x >> 16),
            ];
            assert_eq!(
                row_lane(&out, 2, n),
                want,
                "packed {d0:#x} {d1:#x} lane {n}"
            );
        }
    }
}

#[test]
fn a_32_bit_row_beside_the_half_rows_keeps_its_four_floats() {
    let widths = ParamWidths::with_half_rows([1]);
    let words = half_words(&[
        exp_inst(12, 0xF, [2, 3, 4, 8], false),
        exp_inst(32, 0xF, [2, 3, 4, 8], false),
        exp_inst(33, 0xF, [20, 21, 0, 0], true),
        exp_inst(20, 0x1, [14, NO_EXPORT, NO_EXPORT, NO_EXPORT], false),
    ]);
    let module = emit_with(&words, &widths, "mesh_half_and_f32_rows").expect("emit");
    let out = run3(&module, m0(3, 1), 0x3C00_4000, 0x3555_BC00);
    let (pos, _) = model(3, 1);
    assert_eq!(&out[&(30, 0)][..], &pos[..], "the 32-bit row");
    assert_eq!(positions(&out), pos);
    assert_eq!(
        row_lane(&out, 1, 2),
        [widen(0x4002), widen(0x3C00), widen(0xBC02), widen(0x3555)]
    );
    // Slots at or past the vertex count are not written.
    assert_eq!(row_lane(&out, 1, 3), [0; 4]);
}

#[test]
fn a_disabled_dword_leaves_its_components_unwritten() {
    let widths = ParamWidths::with_half_rows([1]);
    let (d0, d1) = (0x3C00_4000, 0x3555_BC00);
    for (case, (export, want)) in [
        // A compressed export's VGPR pair enables both halves together.
        (
            exp_inst(33, 0x3, [20, 21, 0, 0], true),
            [widen(0x4000), widen(0x3C00), 0, 0],
        ),
        (
            exp_inst(33, 0xC, [20, 21, 0, 0], true),
            [0, 0, widen(0xBC00), widen(0x3555)],
        ),
        (exp_inst(33, 0x0, [20, 21, 0, 0], true), [0; 4]),
        // A plain export enables a dword per EN bit.
        (
            exp_inst(33, 0x1, [20, 21, 0, 0], false),
            [widen(0x4000), widen(0x3C00), 0, 0],
        ),
        (
            exp_inst(33, 0x2, [20, 21, 0, 0], false),
            [0, 0, widen(0xBC00), widen(0x3555)],
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let words = half_words(&[export]);
        let module = emit_with(&words, &widths, &format!("mesh_half_enable_{case}")).expect("emit");
        // m0: one vertex, so only lane 0 writes (its dwords are d0 and d1).
        let out = run3(&module, m0(1, 0), d0, d1);
        assert_eq!(row_lane(&out, 1, 0), want, "{export:x?}");
    }
}

#[test]
fn a_lane_the_exec_mask_removes_writes_no_half_row() {
    let widths = ParamWidths::with_half_rows([1]);
    let mut w = prologue();
    w.extend([vop2(37, 20, 3, 1), vop2(37, 21, 4, 1)]);
    w.push(vopc(0xD2, 128, 1)); // v_cmpx_eq_u32 0, v1: lane 0 only
    w.extend(exp_inst(33, 0xF, [20, 21, 0, 0], true));
    w.push(S_ENDPGM);
    let module = emit_with(&w, &widths, "mesh_half_exec").expect("emit");
    let out = run3(&module, m0(4, 0), 0x3C00_4000, 0x3555_BC00);
    assert_eq!(
        row_lane(&out, 1, 0),
        half_row_of(0x3C00_4000, 0x3555_BC00, 0)
    );
    for n in 1..VMAX {
        assert_eq!(row_lane(&out, 1, n), [0; 4], "lane {n}");
    }
}

#[test]
fn the_default_widths_are_the_existing_entry_point() {
    let program = build(&triangle_words(), false);
    let io = io_of(&program);
    let (root, bindings) = root();
    let options = MeshOptions { flip_y: true };
    let plain = emit_mesh_root(&program, &io, &root, &bindings, shape(), options).expect("plain");
    for widths in [ParamWidths::default(), ParamWidths::with_half_rows([1, 2])] {
        // A row the program never writes as halves changes nothing.
        let with = emit_mesh_root_with(&program, &io, &root, &bindings, shape(), options, &widths)
            .expect("with");
        assert_eq!(plain.words, with.words);
    }
}

#[test]
fn half_row_exports_refuse_what_they_cannot_carry() {
    let widths = ParamWidths::with_half_rows([1]);
    let one = |export: [u32; 2]| half_words(&[export]);
    // A compressed export of a row the caller did not declare 16-bit, of
    // `pos0` and under the default widths keeps the stage's own refusal.
    for (export, w) in [
        (exp_inst(32, 0xF, [20, 21, 0, 0], true), &widths),
        (exp_inst(34, 0xF, [20, 21, 0, 0], true), &widths),
        (exp_inst(12, 0xF, [20, 21, 0, 0], true), &widths),
        (
            exp_inst(33, 0xF, [20, 21, 0, 0], true),
            &ParamWidths::default(),
        ),
    ] {
        assert_eq!(refuse_with(&one(export), w), "mesh compressed export");
    }
    // A plain export reaches dwords 0 and 1 of a half row only.
    for en in [0x4, 0x8, 0xF, 0x7] {
        assert_eq!(
            refuse_with(&one(exp_inst(33, en, [20, 21, 20, 21], false)), &widths),
            "16-bit row dword",
            "EN {en:#x}"
        );
    }
    // A compressed export enables a VGPR's two halves together.
    for en in [0x1, 0x2, 0x4, 0x8, 0x7] {
        assert_eq!(
            refuse_with(&one(exp_inst(33, en, [20, 21, 0, 0], true)), &widths),
            "compressed export enable",
            "EN {en:#x}"
        );
    }
}

#[test]
fn the_mesh_stage_and_the_pixel_stage_share_one_width_contract() {
    let mesh = ParamWidths::with_half_rows([1, 2]);
    assert!(check_param_link(&mesh, &ParamWidths::with_half_rows([2, 1]), &[0, 1, 2]).is_ok());
    for pixel in [ParamWidths::default(), ParamWidths::with_half_rows([1])] {
        assert!(matches!(
            check_param_link(&mesh, &pixel, &[0, 1, 2]),
            Err(ShaderError::Unsupported {
                what: "param width mismatch",
                ..
            })
        ));
    }
}

/// The `prologue()` (lane in `v1`), lane `n`'s `v20 = d0 + n`, `v21 = d1 + n`
/// and the literal dwords `v22`, `v23`, then `exports` (#363's mesh tests).
fn split_mesh_words(exports: &[[u32; 2]]) -> Vec<u32> {
    let mut w = prologue();
    w.extend([
        vop2(37, 20, 3, 1),
        vop2(37, 21, 4, 1),
        vop1(1, 22, 255),
        0x0001_3C00,
        vop1(1, 23, 255),
        0x4000_FBFF,
    ]);
    for e in exports {
        w.extend(e);
    }
    w.push(S_ENDPGM);
    w
}

#[test]
fn a_mesh_split_plain_export_widens_into_both_rows() {
    let widths = ParamWidths::with_half_rows([1, 2]).with_split_half_rows([1]);
    let (d0, d1) = (0x3C00_4000u32, 0x3555_BC00u32);
    let second = [widen(0x3C00), widen(0x0001), widen(0xFBFF), widen(0x4000)];
    for (en, want2, tag) in [
        (0xF, second, "mesh_half_split"),
        (0x7, [second[0], second[1], 0, 0], "mesh_half_split_en7"),
    ] {
        let words = split_mesh_words(&[exp_inst(33, en, [20, 21, 22, 23], false)]);
        let module = emit_with(&words, &widths, tag).expect("emit");
        let out = run3(&module, m0(4, 0), d0, d1);
        for n in 0..4 {
            assert_eq!(
                row_lane(&out, 1, n),
                half_row_of(d0, d1, n as u32),
                "row 1 lane {n} EN {en:#x}"
            );
            assert_eq!(row_lane(&out, 2, n), want2, "row 2 lane {n} EN {en:#x}");
        }
        assert_eq!(row_lane(&out, 1, 4), [0; 4], "row 1 past the count");
        assert_eq!(row_lane(&out, 2, 4), [0; 4], "row 2 past the count");
    }
}

#[test]
fn a_mesh_split_export_in_a_loop_body_translates() {
    // #363 round 2: a split export inside a loop body (two iterations of a
    // scalar counter) satisfies the split declaration and writes both rows.
    let widths = ParamWidths::with_half_rows([1, 2]).with_split_half_rows([1]);
    let (d0, d1) = (0x3C00_4000u32, 0x3555_BC00u32);
    let mut w = prologue();
    w.extend([
        vop2(37, 20, 3, 1),
        vop2(37, 21, 4, 1),
        vop1(1, 22, 255),
        0x0001_3C00,
        vop1(1, 23, 255),
        0x4000_FBFF,
        sop1(3, 5, 128), // s_mov_b32 s5, 0
    ]);
    let header = w.len();
    w.extend(exp_inst(33, 0xF, [20, 21, 22, 23], false));
    w.extend([0x8005_8105, 0xBF07_8205]); // s_add_u32 s5, s5, 1 ; s_cmp_lg_u32 s5, 2
    let branch_at = w.len();
    let imm = (header as i32 - branch_at as i32 - 1) as u32 & 0xFFFF;
    w.push(0xBF85_0000 | imm); // s_cbranch_scc1 -> header
    w.push(S_ENDPGM);
    let module = emit_with(&w, &widths, "mesh_half_split_loop").expect("emit");
    let out = run3(&module, m0(4, 0), d0, d1);
    let second = [widen(0x3C00), widen(0x0001), widen(0xFBFF), widen(0x4000)];
    for n in 0..4 {
        assert_eq!(
            row_lane(&out, 1, n),
            half_row_of(d0, d1, n as u32),
            "row 1 lane {n}"
        );
        assert_eq!(row_lane(&out, 2, n), second, "row 2 lane {n}");
    }
}

#[test]
fn mesh_split_refusals_by_name() {
    let four = exp_inst(33, 0xF, [20, 21, 22, 23], false);
    let packed_next = exp_inst(34, 0x3, [20, 21, 0, 0], false);
    let compr_next = exp_inst(34, 0xF, [20, 21, 0, 0], true);
    let no_split = ParamWidths::with_half_rows([1, 2]);
    let split = ParamWidths::with_half_rows([1, 2]).with_split_half_rows([1]);
    let cases: Vec<(Vec<[u32; 2]>, ParamWidths, &str)> = vec![
        (vec![four], no_split.clone(), "16-bit row dword"),
        // The one-away class without a split declaration.
        (vec![four, packed_next], no_split, "16-bit row dword"),
        (
            vec![four],
            ParamWidths::with_half_rows([1]).with_split_half_rows([1]),
            "split half row",
        ),
        (
            vec![four],
            ParamWidths::with_half_rows([2]).with_split_half_rows([1]),
            "split half row",
        ),
        (
            vec![four, packed_next],
            split.clone(),
            "split half row conflict",
        ),
        (vec![packed_next], split.clone(), "split half row conflict"),
        (vec![compr_next], split.clone(), "split half row conflict"),
        // A split declaration the program never writes dwords 2/3 under
        // (#363 round 1, fix 4), packed or compressed.
        (
            vec![exp_inst(33, 0x3, [20, 21, 0, 0], false)],
            split.clone(),
            "split half row",
        ),
        (
            vec![exp_inst(33, 0xF, [20, 21, 0, 0], true)],
            split,
            "split half row",
        ),
        // A split at the last parameter row would declare Location 32.
        (
            vec![exp_inst(63, 0xF, [20, 21, 22, 23], false)],
            ParamWidths::with_half_rows([31, 32]).with_split_half_rows([31]),
            "split half row",
        ),
    ];
    for (exports, widths, want) in cases {
        assert_eq!(
            refuse_with(&split_mesh_words(&exports), &widths),
            want,
            "{exports:x?}"
        );
    }
}

/// `gfxstage --f16io`'s mesh half (#363), word for word
/// (`bin/gfxstage/f16split.rs`; change both): the demo_half program's
/// positions and per-triangle dwords, but `param1` is a plain 4-dword
/// export of `[v14, v17, v18, v19]` split into rows 1 and 2.
fn demo_split_mesh_words() -> Vec<u32> {
    let [[a0, a1], [b0, b1]] = [[0x7BFF_0001u32, 0x03FF_FBFF], [0xBC00_3C00, 0x4000_3555]];
    let [c0, c1] = [0x0001_3C00u32, 0x4000_FBFF];
    let mut w = vec![
        sop1(3, M0, 0),
        0xBF90_0009,
        0xD765_0001,
        0x0001_00C1,
        vop2(37, 9, 129, 1),
        vop2(22, 9, 130, 9),
        vop2(38, 10, 128, 9),
        vop1(6, 11, 257),
        vop2(8, 11, 255, 11),
        0.4f32.to_bits(),
        vop1(6, 12, 256 + 9),
        vop2(8, 12, 255, 12),
        0.2f32.to_bits(),
        vop2(4, 11, 256 + 11, 12),
        vop2(3, 2, 255, 11),
        (-0.9f32).to_bits(),
        vop2(27, 13, 129, 1),
        vop1(6, 13, 256 + 13),
        vop2(8, 13, 255, 13),
        1.5f32.to_bits(),
        vop2(3, 3, 255, 13),
        (-0.75f32).to_bits(),
        vop1(1, 4, 128),
        vop1(1, 8, 242),
    ];
    w.extend(vop2_literal(27, 14, 10, a0 ^ b0));
    w.extend(vop2_literal(29, 14, 14, a0));
    w.extend(vop2_literal(27, 17, 10, a1 ^ b1));
    w.extend(vop2_literal(29, 17, 17, a1));
    w.extend([vop1(1, 18, 255), c0, vop1(1, 19, 255), c1]);
    w.extend(vop2_literal(11, 15, 1, 0x0030_0C03));
    w.extend(vop2_literal(37, 15, 15, 0x0020_0400));
    let done = |target, en, v, compr| {
        let mut e = exp_inst(target, en, v, compr);
        e[0] |= 1 << 11;
        e
    };
    w.extend(exp_inst(12, 0xF, [2, 3, 4, 8], false));
    w.extend(exp_inst(33, 0xF, [14, 17, 18, 19], false));
    w.push(vopc(0xD4, 130, 1));
    w.extend(done(20, 0x1, [15, 0, 0, 0], false));
    w.push(S_ENDPGM);
    w
}

fn demo_split_pixel_words() -> Vec<u32> {
    use super::half_interp::{p1ll, p2h};
    let mut w = Vec::new();
    for (chan, (d, p1)) in [(3, 4), (5, 6), (7, 8), (9, 10)].into_iter().enumerate() {
        let chan = chan as u32;
        w.extend(p1ll(d, 1, chan, 0, 0));
        w.extend(p2h(d, 1, chan, 0, 1, d, false));
        w.extend(p1ll(p1, 1, chan, 1, 0));
        w.extend(p2h(d, 1, chan, 1, 1, p1, true));
    }
    let exp = |target, en, v, compr, done: bool| {
        let mut e = exp_inst(target, en, v, compr);
        e[0] |= u32::from(done) << 11;
        e
    };
    w.extend(exp(0, 0xF, [3, 5, 0, 0], true, false));
    w.extend(exp(1, 0xF, [7, 9, 0, 0], true, true));
    w.push(S_ENDPGM);
    w
}

#[test]
fn the_mesh_split_demo_pair_carries_eight_halves_through_both_rows() {
    let (root, bindings) = (
        RootBlock::layout(&[RootShape::Constants(1)], false).expect("root"),
        [(0, SgprBinding::Constant { field: 0, dword: 0 })],
    );
    let shape = MeshShape {
        group_size: 32,
        max_vertices: 6,
        max_primitives: 2,
        topology: MeshTopology::Triangles,
        lds_bytes: 0,
    };
    let widths = ParamWidths::with_half_rows([1, 2]).with_split_half_rows([1]);
    let program = build(&demo_split_mesh_words(), false);
    let mesh = emit_mesh_root_with(
        &program,
        &io_of(&program),
        &root,
        &bindings,
        shape,
        MeshOptions { flip_y: true },
        &widths,
    )
    .expect("mesh");
    dump_module("mesh_half_split_demo", &mesh.words);
    let mut memory = std::collections::BTreeMap::new();
    let out = eval_spirv_stage_wave(&mesh.words, &[6 | 2 << 12], 32, &mut memory, &[]);
    assert_eq!(counts(&out), (6, 2));
    let triangles = [[0x7BFF_0001u32, 0x03FF_FBFF], [0xBC00_3C00, 0x4000_3555]];
    let second = [0x0001_3C00u32, 0x4000_FBFF];
    let widened = |d: u32| [widen(d & 0xFFFF), widen(d >> 16)];
    let mut rows = Vec::new();
    for n in 0..6 {
        let [x0, x1] = triangles[n / 3];
        let first: Vec<u32> = [widened(x0), widened(x1)].concat();
        let want2: Vec<u32> = [widened(second[0]), widened(second[1])].concat();
        assert_eq!(row_lane(&out, 1, n), first[..], "row 1 vertex {n}");
        assert_eq!(row_lane(&out, 2, n), want2[..], "row 2 vertex {n}");
        rows.push((first, want2));
    }
    let pixel = build(&demo_split_pixel_words(), false);
    let inputs: Vec<(Value, Input)> = [(0u8, 0u8), (1, 1)]
        .into_iter()
        .filter_map(|(reg, index)| {
            let (_, value) = pixel.inputs.iter().find(|(r, _)| *r == Reg::V(reg))?;
            let kind = crate::io::Barycentric::PerspectiveCenter;
            Some((*value, Input::Barycentric { kind, index }))
        })
        .collect();
    let pio = Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let fragment = emit_fragment_root_with(&pixel, &pio, &root, &[], &widths).expect("fragment");
    dump_module("mesh_half_split_demo_pixel", &fragment.words);
    for t in 0..2 {
        let (first, second) = &rows[3 * t];
        let interpolant = [
            (30, 1, first.clone().try_into().unwrap()),
            (30, 2, second.clone().try_into().unwrap()),
        ];
        let colours = eval_spirv_stage(&fragment.words, &[], &mut memory, &interpolant);
        assert_eq!(colours[&(30, 0)], first[..], "target 0 triangle {t}");
        assert_eq!(colours[&(30, 1)], second[..], "target 1 triangle {t}");
    }
    // Without the split declaration the pixel pairs refuse channels 2 and 3.
    assert_eq!(
        match emit_fragment_root_with(
            &pixel,
            &pio,
            &root,
            &[],
            &ParamWidths::with_half_rows([1, 2])
        ) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            other => panic!("expected a refusal, got {:?}", other.map(|m| m.words.len())),
        },
        "interp f16 channel"
    );
}

/// `gfxstage --mesh`'s half-row pair, word for word
/// (`bin/gfxstage/meshhalf.rs`; change both).
fn demo_half_mesh_words() -> Vec<u32> {
    let [[a0, a1], [b0, b1]] = [[0x7BFF_0001u32, 0x03FF_FBFF], [0xBC00_3C00, 0x4000_3555]];
    let mut w = vec![
        sop1(3, M0, 0),
        0xBF90_0009,
        0xD765_0001,
        0x0001_00C1,
        vop2(37, 9, 129, 1),
        vop2(22, 9, 130, 9),
        vop2(38, 10, 128, 9),
        vop1(6, 11, 257),
        vop2(8, 11, 255, 11),
        0.4f32.to_bits(),
        vop1(6, 12, 256 + 9),
        vop2(8, 12, 255, 12),
        0.2f32.to_bits(),
        vop2(4, 11, 256 + 11, 12),
        vop2(3, 2, 255, 11),
        (-0.9f32).to_bits(),
        vop2(27, 13, 129, 1),
        vop1(6, 13, 256 + 13),
        vop2(8, 13, 255, 13),
        1.5f32.to_bits(),
        vop2(3, 3, 255, 13),
        (-0.75f32).to_bits(),
        vop1(1, 4, 128),
        vop1(1, 8, 242),
        vop1(1, 6, 240),
        vop1(1, 7, 244),
        vop1(6, 16, 256 + 9),
    ];
    w.extend(vop2_literal(27, 14, 10, a0 ^ b0));
    w.extend(vop2_literal(29, 14, 14, a0));
    w.extend(vop2_literal(27, 17, 10, a1 ^ b1));
    w.extend(vop2_literal(29, 17, 17, a1));
    w.extend(vop2_literal(11, 15, 1, 0x0030_0C03));
    w.extend(vop2_literal(37, 15, 15, 0x0020_0400));
    let done = |target, en, v, compr| {
        let mut e = exp_inst(target, en, v, compr);
        e[0] |= 1 << 11;
        e
    };
    w.extend(exp_inst(12, 0xF, [2, 3, 4, 8], false));
    w.extend(exp_inst(32, 0xF, [16, 6, 7, 8], false));
    w.extend(exp_inst(33, 0xF, [14, 17, 0, 0], true));
    w.extend(exp_inst(34, 0x3, [17, 14, 0, 0], false));
    w.push(vopc(0xD4, 130, 1));
    w.extend(done(20, 0x1, [15, 0, 0, 0], false));
    w.push(S_ENDPGM);
    w
}

fn demo_half_pixel_words() -> Vec<u32> {
    use super::half_interp::{p1ll, p2h};
    let mut w = Vec::new();
    for (row, regs) in [(1, [(3, 4), (5, 6)]), (2, [(7, 8), (9, 10)])] {
        for (chan, (d, p1)) in regs.into_iter().enumerate() {
            let chan = chan as u32;
            w.extend(p1ll(d, row, chan, 0, 0));
            w.extend(p2h(d, row, chan, 0, 1, d, false));
            w.extend(p1ll(p1, row, chan, 1, 0));
            w.extend(p2h(d, row, chan, 1, 1, p1, true));
        }
    }
    let exp = |target, en, v, compr, done: bool| {
        let mut e = exp_inst(target, en, v, compr);
        e[0] |= u32::from(done) << 11;
        e
    };
    w.extend(exp(0, 0xF, [3, 5, 0, 0], true, false));
    w.extend(exp(1, 0xF, [7, 9, 0, 0], true, false));
    for c in 0..4 {
        w.push(0xC800_0000 | ((12 + c) << 18) | (2 << 16) | (c << 8) | 2);
    }
    w.extend(exp(2, 0xF, [12, 13, 14, 15], false, true));
    w.push(S_ENDPGM);
    w
}

#[test]
fn the_half_row_demo_pair_carries_each_triangles_halves_to_the_pixel_program() {
    let (root, bindings) = (
        RootBlock::layout(&[RootShape::Constants(1)], false).expect("root"),
        [(0, SgprBinding::Constant { field: 0, dword: 0 })],
    );
    let shape = MeshShape {
        group_size: 32,
        max_vertices: 6,
        max_primitives: 2,
        topology: MeshTopology::Triangles,
        lds_bytes: 0,
    };
    let widths = ParamWidths::with_half_rows([1, 2]);
    let words = demo_half_mesh_words();
    let program = build(&words, false);
    let mesh = emit_mesh_root_with(
        &program,
        &io_of(&program),
        &root,
        &bindings,
        shape,
        MeshOptions { flip_y: true },
        &widths,
    )
    .expect("mesh");
    dump_module("mesh_half_demo", &mesh.words);
    let mut memory = std::collections::BTreeMap::new();
    let out = eval_spirv_stage_wave(&mesh.words, &[6 | 2 << 12], 32, &mut memory, &[]);
    assert_eq!(counts(&out), (6, 2));
    // The two triangles' primitive words, then each vertex's rows.
    assert_eq!(&indices(&out)[..6], [0, 1, 2, 3, 4, 5]);
    let triangles = [[0x7BFF_0001u32, 0x03FF_FBFF], [0xBC00_3C00, 0x4000_3555]];
    let halves = |d: u32| [widen(d & 0xFFFF), widen(d >> 16)];
    let mut rows = Vec::new();
    for n in 0..6 {
        let [x0, x1] = triangles[n / 3];
        let first = [halves(x0), halves(x1)].concat();
        let second = [halves(x1), halves(x0)].concat();
        assert_eq!(
            row_lane(&out, 1, n),
            first[..],
            "compressed row, vertex {n}"
        );
        assert_eq!(row_lane(&out, 2, n), second[..], "packed row, vertex {n}");
        let t = (n / 3) as f32;
        assert_eq!(
            row_lane(&out, 0, n),
            [
                t.to_bits(),
                0.5f32.to_bits(),
                2.0f32.to_bits(),
                1.0f32.to_bits()
            ]
        );
        rows.push((first, second));
    }

    // The pixel program on the rasterizer's interpolant: every vertex of a
    // triangle holds the same row, so the interpolant is that row, and each
    // half rounds back to itself.
    let pixel = build(&demo_half_pixel_words(), false);
    let inputs: Vec<(Value, Input)> = [(0u8, 0u8), (1, 1)]
        .into_iter()
        .filter_map(|(reg, index)| {
            let (_, value) = pixel.inputs.iter().find(|(r, _)| *r == Reg::V(reg))?;
            let kind = crate::io::Barycentric::PerspectiveCenter;
            Some((*value, Input::Barycentric { kind, index }))
        })
        .collect();
    let pio = Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let fragment = emit_fragment_root_with(&pixel, &pio, &root, &[], &widths).expect("fragment");
    dump_module("mesh_half_demo_pixel", &fragment.words);
    for t in 0..2 {
        let (first, second) = &rows[3 * t];
        let interpolant = [
            (30, 0, row_lane(&out, 0, 3 * t)),
            (30, 1, first.clone().try_into().unwrap()),
            (30, 2, second.clone().try_into().unwrap()),
        ];
        let colours = eval_spirv_stage(&fragment.words, &[], &mut memory, &interpolant);
        // A compressed MRT export hands the f32 of each half to the target.
        assert_eq!(colours[&(30, 0)], first[..], "target 0, triangle {t}");
        assert_eq!(colours[&(30, 1)], second[..], "target 1, triangle {t}");
        assert_eq!(colours[&(30, 2)], row_lane(&out, 0, 3 * t), "target 2");
    }
    // The pixel stage built from the default widths refuses the half row.
    assert_eq!(
        match emit_fragment_root_with(&pixel, &pio, &root, &[], &ParamWidths::default()) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            other => panic!("expected a refusal, got {:?}", other.map(|m| m.words.len())),
        },
        "interp f16 on a 32-bit row"
    );
}

// ---------------------------------------------------------------------------
// RFC 0014 S8c: the wave-state mode, `SubgroupId * W + lane`.
// ---------------------------------------------------------------------------

use super::{SubgroupLayout, eval_mesh_group_subgroups};

/// A root of two constants: `s2` is M0's value (as `send` reads it) and `s1`
/// is the lowest lane that stays in the EXEC region.
fn wave_root() -> (RootBlock, [(u8, SgprBinding); 2]) {
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    (
        root,
        [
            (2, SgprBinding::Constant { field: 0, dword: 0 }),
            (1, SgprBinding::Constant { field: 0, dword: 1 }),
        ],
    )
}

/// How the wave-state program narrows EXEC for its region.
#[derive(Clone, Copy, PartialEq)]
enum Region {
    /// `s_and_saveexec` of `vcc`, `s_cbranch_execz` over the region, and the
    /// restore of EXEC after it: `v_readfirstlane_b32` of the thread index and
    /// `v_readlane_b32` of the wave's last lane read inside the region.
    Exec,
    /// `s_cbranch_vccz` over `v_mov_b32 v15, 5`: any lane at or above the
    /// threshold sets it for every lane.
    Vcc,
}

/// The wave-state strip program. `v1` is the thread index (`wave * W + lane`
/// of the program's own arithmetic from `s3` in the join form), `v18` the
/// lane; the region's two results land in `v15` and `v16`, and every lane
/// exports vertex `t` at `(t, v15, v16, 1)` and primitive `t` as
/// `(t, t + 1, t + 2)`.
fn wave_state_words(wave64: bool, join: Option<u32>, region: Region) -> Vec<u32> {
    let width = if wave64 { 64 } else { 32 };
    let mut w = Vec::new();
    if let Some(c) = join {
        w.extend(guard(S_CMP_EQ_U32, c, S_CBRANCH_SCC0));
    }
    w.extend(send());
    w.extend(mbcnt_lo(1, ALL_ONES));
    if wave64 {
        w.extend([0xD766_0001, (257 << 9) | 193]); // v_mbcnt_hi_u32_b32 v1, -1, v1
    }
    w.push(vop1(1, 18, 256 + 1)); // v_mov_b32 v18, v1: the lane
    if join.is_some() {
        w.push(vop1(1, 17, 4)); // v_mov_b32 v17, s4
        w.extend(wave_index_in_s4(wave64));
        w.push(vop2(37, 1, 256 + 17, 1)); // v_add_nc_u32 v1, v17, v1
    }
    w.extend([
        vop1(1, 15, 128),  // v_mov_b32 v15, 0
        vop1(1, 16, 128),  // v_mov_b32 v16, 0
        vopc(0xC3, 1, 18), // v_cmp_le_u32 vcc, s1, v18
    ]);
    match region {
        Region::Exec => w.extend([
            sop1(0x24, 12, 106), // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0005,         // s_cbranch_execz over the region
            vop1(2, 5, 256 + 1), // v_readfirstlane_b32 s5, v1
            vop1(1, 15, 5),      // v_mov_b32 v15, s5
            0xD760_0006,         // v_readlane_b32 s6, v1, W - 1
            257 | ((127 + width) << 9),
            vop1(1, 16, 6),   // v_mov_b32 v16, s6
            sop1(4, 126, 12), // s_mov_b64 exec, s[12:13]
        ]),
        Region::Vcc => w.extend([
            0xBF86_0001,      // s_cbranch_vccz over the next instruction
            vop1(1, 15, 133), // v_mov_b32 v15, 5
        ]),
    }
    w.extend([
        vop1(6, 2, 256 + 1),  // v_cvt_f32_u32 v2, v1
        vop1(6, 3, 256 + 15), // v_cvt_f32_u32 v3, v15
        vop1(6, 4, 256 + 16), // v_cvt_f32_u32 v4, v16
        vop1(1, 8, 242),      // v_mov_b32 v8, 1.0
        vop2(37, 9, 129, 1),
        vop2(26, 10, 138, 9),
        vop2(37, 11, 130, 1),
        vop2(26, 12, 148, 11),
        vop2(28, 13, 256 + 1, 10),
        vop2(28, 14, 256 + 13, 12),
    ]);
    exports(&mut w);
    w.push(S_ENDPGM);
    w
}

fn emit_wave_state(
    words: &[u32],
    wave64: bool,
    shape: MeshShape,
    tag: &str,
) -> Result<SpirvModule, ShaderError> {
    let program = build(words, wave64);
    let (root, bindings) = wave_root();
    let module = emit_mesh_root(
        &program,
        &io_of_wave(&program),
        &root,
        &bindings,
        shape,
        MeshOptions::default(),
    )?;
    dump_module(tag, &module.words);
    Ok(module)
}

/// RFC 0014 sections 5.2 and 5.4 to 5.6 for `wave_state_words`, written from
/// the ISA's rules for the narrowed wave: with `T < W`, a lane `>= T` reads
/// the first active lane's thread index (`wave * W + T`) and the last lane's
/// (`wave * W + W - 1`); the other lanes keep 0. `Region::Vcc` gives every
/// lane 5 when any lane of its wave is at or above `T`.
fn wave_state_model(
    region: Region,
    (v, p): (u32, u32),
    shape: MeshShape,
    width: u32,
    threshold: u32,
) -> (Vec<u32>, Vec<u32>) {
    let v = v.min(shape.max_vertices);
    let p = if v == 0 {
        0
    } else {
        p.min(shape.max_primitives)
    };
    let lanes = shape.group_size;
    let mut positions = vec![POISON; shape.max_vertices as usize * 4];
    for t in 0..v.min(lanes) {
        let (wave, lane) = (t / width, t % width);
        let any = threshold < width;
        let (first, count) = match region {
            Region::Exec if any && lane >= threshold => {
                (wave * width + threshold, wave * width + width - 1)
            }
            Region::Vcc if any => (5, 0),
            _ => (0, 0),
        };
        let n = t as usize;
        positions[n * 4..n * 4 + 4].copy_from_slice(&[
            f(t as f32),
            f(first as f32),
            f(count as f32),
            f(1.0),
        ]);
    }
    let mut indices = vec![POISON; shape.max_primitives as usize * 3];
    for slot in 0..p {
        let tri = if slot < lanes && slot + 2 < v {
            [slot, slot + 1, slot + 2]
        } else {
            [0; 3]
        };
        indices[slot as usize * 3..slot as usize * 3 + 3].copy_from_slice(&tri);
    }
    (positions, indices)
}

fn run_wave_state(
    module: &SpirvModule,
    shape: MeshShape,
    (v, p, threshold): (u32, u32, u32),
    layout: SubgroupLayout,
) -> Outputs {
    eval_mesh_group_subgroups(
        &module.words,
        &[m0(v, p), threshold],
        shape.group_size as usize,
        &[],
        POISON,
        layout,
    )
}

fn check_wave_state(
    out: &Outputs,
    region: Region,
    request: (u32, u32, u32),
    shape: MeshShape,
    width: u32,
    what: &str,
) {
    let (v, p, threshold) = request;
    let (pos, idx) = wave_state_model(region, (v, p), shape, width, threshold);
    let v_want = v.min(shape.max_vertices);
    let p_want = if v_want == 0 {
        0
    } else {
        p.min(shape.max_primitives)
    };
    assert_eq!(counts(out), (v_want, p_want), "{what}: counts");
    assert_eq!(positions(out), pos, "{what}: positions");
    assert_eq!(out[&(30, 0)], pos, "{what}: param0");
    assert_eq!(indices(out), idx, "{what}: indices");
}

fn ascending(width: usize) -> SubgroupLayout {
    SubgroupLayout {
        width,
        reversed: false,
    }
}

#[test]
fn a_read_of_the_first_active_lane_follows_the_wave_not_the_invocation() {
    for wave64 in [false, true] {
        let width = if wave64 { 64 } else { 32 };
        let shape = group_shape(width, width, 4);
        let words = wave_state_words(wave64, None, Region::Exec);
        let module = emit_wave_state(
            &words,
            wave64,
            shape,
            &format!("mesh_wave_state_exec_w{width}"),
        )
        .expect("emit");
        // The one structural fact: the module asks for its exact wave width.
        assert_eq!(module.required_subgroup_size, Some(width));
        // Thresholds: a lane inside the group, the last lane, none at all (the
        // EXEC branch is taken and the region never runs), and lane 0 (every
        // lane active, the first is lane 0).
        for threshold in [0, 8, width - 1, width, 1000] {
            for request in [(width, 4), (width - 5, 3), (3, 1)] {
                let out = run_wave_state(
                    &module,
                    shape,
                    (request.0, request.1, threshold),
                    ascending(width as usize),
                );
                let what = format!("W {width} T {threshold} V {} P {}", request.0, request.1);
                check_wave_state(
                    &out,
                    Region::Exec,
                    (request.0, request.1, threshold),
                    shape,
                    width,
                    &what,
                );
            }
        }
    }
}

#[test]
fn a_vcc_branch_decides_for_the_whole_wave() {
    let width = 32;
    let shape = group_shape(width, width, 4);
    let words = wave_state_words(false, None, Region::Vcc);
    let module = emit_wave_state(&words, false, shape, "mesh_wave_state_vcc").expect("emit");
    assert_eq!(module.required_subgroup_size, Some(32));
    for threshold in [0, 20, 31, 32] {
        let out = run_wave_state(&module, shape, (32, 4, threshold), ascending(32));
        check_wave_state(
            &out,
            Region::Vcc,
            (32, 4, threshold),
            shape,
            32,
            &format!("T {threshold}"),
        );
    }
}

#[test]
fn real_subgroups_in_any_order_give_the_same_slots() {
    // Two wave32s (or two wave64s) join on the published counts, and each
    // wave's first active lane is its own: the thread index is `SubgroupId *
    // W + lane`, which with the subgroups reversed is not
    // `LocalInvocationIndex`. A module that mixed the two would put a
    // vertex's position and its primitive's index in different slots.
    for wave64 in [false, true] {
        let width = if wave64 { 64 } else { 32 };
        let shape = group_shape(2 * width, 2 * width, 8);
        for sending_wave in [0, 1] {
            let words = wave_state_words(wave64, Some(sending_wave), Region::Exec);
            let module = emit_wave_state(
                &words,
                wave64,
                shape,
                &format!("mesh_wave_state_join_w{width}_{sending_wave}"),
            )
            .expect("emit");
            assert_eq!(module.required_subgroup_size, Some(width));
            barrier_then_set_outputs(&module.words);
            for reversed in [false, true] {
                let layout = SubgroupLayout {
                    width: width as usize,
                    reversed,
                };
                for threshold in [5, width - 1, width] {
                    let request = (2 * width - 3, 7, threshold);
                    let out = run_wave_state(&module, shape, request, layout);
                    let what = format!(
                        "W {width} sender {sending_wave} reversed {reversed} T {threshold}"
                    );
                    check_wave_state(&out, Region::Exec, request, shape, width, &what);
                }
            }
        }
    }
}

#[test]
fn the_other_wave_operations_are_accepted_and_ask_for_the_width() {
    let (root, bindings) = wave_root();
    let accepted = |words: &[u32], wave64: bool, tag: &str| {
        let width = if wave64 { 64 } else { 32 };
        let program = build(words, wave64);
        let module = emit_mesh_root(
            &program,
            &io_of(&program),
            &root,
            &bindings,
            group_shape(width, 8, 4),
            MeshOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{tag}: {e:?}"));
        dump_module(tag, &module.words);
        assert_eq!(module.required_subgroup_size, Some(width), "{tag}");
    };
    let lane = |mask: u32| {
        let mut w = vec![sop1(3, M0, 2), sendmsg(9)];
        w.extend(mbcnt_lo(1, mask));
        w
    };
    // `v_mbcnt` of a mask that is not all ones.
    let mut mask = lane(126);
    mask.push(S_ENDPGM);
    accepted(&mask, false, "mesh_wave_state_mask");
    // `v_readfirstlane_b32` and `v_readlane_b32`.
    let mut first = lane(ALL_ONES);
    first.extend([vop1(2, 4, 257), S_ENDPGM]);
    accepted(&first, false, "mesh_wave_state_readfirstlane");
    let mut readlane = lane(ALL_ONES);
    readlane.extend([0xD760_0004, 257 | (131 << 9), S_ENDPGM]);
    accepted(&readlane, false, "mesh_wave_state_readlane");
    // The count of the lanes in EXEC, a wave64 mask scan.
    let mut popcount = lane(ALL_ONES);
    popcount.extend([sop1(0x10, 4, 126), S_ENDPGM]);
    accepted(&popcount, true, "mesh_wave_state_popcount");
    // A DPP move.
    let mut dpp = lane(ALL_ONES);
    dpp.extend([
        0x7E04_02FA,
        dpp16_ext(0x111, 0xF, 0xF, true, false, 1),
        S_ENDPGM,
    ]);
    accepted(&dpp, false, "mesh_wave_state_dpp");
    // `ds_swizzle_b32` is a wave shuffle here, not an LDS access.
    let mut swizzle = lane(ALL_ONES);
    swizzle.extend([
        0xD8D4_08A0, // ds_swizzle_b32 v5, v1 offset:0x08A0
        0x0500_0001,
        S_ENDPGM,
    ]);
    accepted(&swizzle, false, "mesh_wave_state_swizzle");
}

#[test]
fn a_lane_local_program_stays_lane_local() {
    // No whole-wave decision: no subgroup is requested and the module reads
    // `LocalInvocationIndex`, as in S8a and S8b.
    let program = build(&triangle_words(), false);
    let module = emit(
        &program,
        &io_of(&program),
        "mesh_still_lane_local",
        MeshOptions::default(),
    );
    assert_eq!(module.required_subgroup_size, None);
}

#[test]
fn wave_state_refusals_are_named() {
    let (wave_block, wave_bindings) = wave_root();
    let refuse_wave = |words: &[u32], shape: MeshShape| match emit_mesh_root(
        &build(words, false),
        &io_of(&build(words, false)),
        &wave_block,
        &wave_bindings,
        shape,
        MeshOptions::default(),
    ) {
        Err(ShaderError::Unsupported { what, .. }) => what,
        other => panic!("expected a refusal, got {:?}", other.map(|m| m.words.len())),
    };
    let refuse_wave_w64 = |words: &[u32], shape: MeshShape| match emit_mesh_root(
        &build(words, true),
        &io_of(&build(words, true)),
        &wave_block,
        &wave_bindings,
        shape,
        MeshOptions::default(),
    ) {
        Err(ShaderError::Unsupported { what, .. }) => what,
        other => panic!("expected a refusal, got {:?}", other.map(|m| m.words.len())),
    };
    // A wave-state group is whole waves: 48 lanes of wave32 is not.
    let words = wave_state_words(false, Some(0), Region::Exec);
    assert_eq!(
        refuse_wave(&words, group_shape(48, 64, 4)),
        "mesh group size"
    );
    // A DPP that reads an inactive lane (`fi = 1`) in a group that is not whole
    // waves is named by its group, as for any other wave-state program.
    let mut dpp_fi = vec![sop1(3, M0, 2), sendmsg(9)];
    dpp_fi.extend(mbcnt_lo(1, ALL_ONES));
    dpp_fi.extend([
        0x7E04_02FA,
        dpp16_ext(0x111, 0xF, 0xF, true, true, 1),
        S_ENDPGM,
    ]);
    assert_eq!(
        refuse_wave_w64(&dpp_fi, group_shape(100, 8, 4)),
        "mesh group size"
    );
    // The same group of a lane-local program is a partial last wave and fine.
    let words = join_words(false, guard(S_CMP_EQ_U32, 0, S_CBRANCH_SCC0));
    let program = build(&words, false);
    let (lane_root, lane_bindings) = root();
    assert!(
        emit_mesh_root(
            &program,
            &io_of_wave(&program),
            &lane_root,
            &lane_bindings,
            group_shape(48, 64, 4),
            MeshOptions::default(),
        )
        .is_ok()
    );
    // `s_wqm` in lane-bool mode makes Mesh wave-state: non-multiple-of-wave
    // groups refuse as `"mesh group size"`, while whole-wave groups emit
    // with `required_subgroup_size == Some(32)`.
    let wqm = [sop1(3, M0, 2), sendmsg(9), sop1(9, 4, 126), S_ENDPGM];
    assert_eq!(refuse_wave(&wqm, group_shape(16, 8, 4)), "mesh group size");
    let wqm_prog = build(&wqm, false);
    let wqm_mod = emit_mesh_root(
        &wqm_prog,
        &io_of(&wqm_prog),
        &wave_block,
        &wave_bindings,
        group_shape(32, 8, 4),
        MeshOptions::default(),
    )
    .expect("mesh lane-bool s_wqm on whole wave");
    assert_eq!(wqm_mod.required_subgroup_size, Some(32));
    dump_module("mesh_wave_state_s_wqm_all_active", &wqm_mod.words);
}

#[test]
fn mesh_wave_state_s_wqm_quad_or_outputs_exact_quad_values() {
    let (wave_block, wave_bindings) = wave_root();
    let shape = group_shape(32, 32, 4);
    let mut words = vec![sop1(3, M0, 2), sendmsg(9)];
    words.extend(mbcnt_lo(1, ALL_ONES));
    words.extend([
        vop1(6, 2, 256 + 1),          // v_cvt_f32_u32 v2, v1 (x = lane)
        vop1(1, 3, 128),              // v_mov_b32 v3, 0
        vop1(1, 4, 242),              // v_mov_b32 v4, 1.0
        vopc(0xC2, 128 + 5, 1),       // v_cmp_eq_u32 vcc, 5, v1 (lane 5 only)
        sop1(0x09, 4, 106),           // s_wqm_b32 s4, vcc_lo (quad 1: lanes 4..7)
        0xD501_0005,                  // v_cndmask_b32 v5, 0, 1.0, s4
        (4 << 18) | (242 << 9) | 128, // src0 = 0, src1 = 1.0, src2 = s4
    ]);
    words.extend(exp_inst(12, 0xF, [2, 3, 3, 4], false)); // pos0
    words.extend(exp_inst(32, 0xF, [5, 3, 3, 4], false)); // param0
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let module = emit_mesh_root(
        &program,
        &io_of(&program),
        &wave_block,
        &wave_bindings,
        shape,
        MeshOptions::default(),
    )
    .expect("emit mesh s_wqm");
    assert_eq!(module.required_subgroup_size, Some(32));
    dump_module("mesh_wave_state_s_wqm_quad", &module.words);

    let out = eval_mesh_group_subgroups(
        &module.words,
        &[m0(32, 0), 0],
        32,
        &[],
        POISON,
        ascending(32),
    );
    let param0 = &out[&(30, 0)];
    for lane in 0..32usize {
        let want_x = if (4..8).contains(&lane) {
            1.0f32.to_bits()
        } else {
            0
        };
        assert_eq!(param0[lane * 4], want_x, "lane {lane}");
        assert_eq!(param0[lane * 4 + 3], 1.0f32.to_bits(), "lane {lane} w");
    }
}

/// `gantry-host`'s `gfxstage --mesh --wave-state` program
/// (`bin/gfxstage/meshwave.rs`, `wave_words`) in this file's encoders: the
/// join demo's guard, send, thread index and strip, with the EXEC region
/// (`v_cmp_le_u32 vcc, s7, v1`, `s_and_saveexec_b64`, `s_cbranch_execz` over a
/// `v_readfirstlane_b32 s5, v1`, the restore) and the green channel of
/// `param0` read from v5. Root constants `s0 = M0`, `s1` and `s2` the cull and
/// silent lanes (none here) and `s7` the threshold `T`.
fn demo_wave_words(c: u32) -> Vec<u32> {
    let base = demo_join_words(c);
    let mut w = base[..13].to_vec();
    w.extend([
        vop1(1, 15, 128),     // v_mov_b32 v15, 0
        vopc(0xC3, 7, 1),     // v_cmp_le_u32 vcc, s7, v1
        sop1(0x24, 12, 106),  // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0002,          // s_cbranch_execz over the region
        vop1(2, 5, 257),      // v_readfirstlane_b32 s5, v1
        vop1(1, 15, 5),       // v_mov_b32 v15, s5
        sop1(4, 126, 12),     // s_mov_b64 exec, s[12:13]
        vop1(6, 5, 256 + 15), // v_cvt_f32_u32 v5, v15
        vop2(8, 5, 255, 5),   // v_mul_f32 v5, 1/255, v5
        (1.0f32 / 255.0).to_bits(),
    ]);
    let old = exp_inst(32, 0xF, [6, 4, 4, 8], false);
    let strip = &base[13..];
    let at = strip
        .windows(2)
        .position(|pair| pair == old)
        .expect("the parameter export");
    w.extend(&strip[..at]);
    w.extend(exp_inst(32, 0xF, [6, 5, 4, 8], false));
    w.extend(&strip[at + 2..]);
    w
}

#[test]
fn the_wave_state_demo_program_matches_a_model_of_the_strip() {
    const NONE: u32 = u32::MAX;
    let (step_x, step_c) = (2.0f32 / 127.0, 2.0f32 / 255.0);
    let root = RootBlock::layout(&[RootShape::Constants(4)], false).expect("root");
    let binding = |dword| SgprBinding::Constant { field: 0, dword };
    let bindings = [
        (0, binding(0)),
        (1, binding(1)),
        (2, binding(2)),
        (7, binding(3)),
    ];
    let shape = group_shape(128, 128, 128);
    for c in [0, 1] {
        let program = build(&demo_wave_words(c), true);
        let module = emit_mesh_root(
            &program,
            &io_of_wave(&program),
            &root,
            &bindings,
            shape,
            MeshOptions { flip_y: true },
        )
        .expect("emit");
        dump_module(&format!("mesh_wave_state_demo_{c}"), &module.words);
        assert_eq!(module.required_subgroup_size, Some(64));
        barrier_then_set_outputs(&module.words);
        // The demo's six draws, and the layouts a device might give: T = 70
        // makes wave 0 branch over the region and wave 1 not.
        for (v, threshold) in [
            (128, 0),
            (128, 16),
            (128, 40),
            (128, 70),
            (128, 128),
            (100, 40),
        ] {
            for reversed in [false, true] {
                let out = eval_mesh_group_subgroups(
                    &module.words,
                    &[m0(v, 128), NONE, NONE, threshold],
                    128,
                    &[],
                    POISON,
                    SubgroupLayout {
                        width: 64,
                        reversed,
                    },
                );
                let what = format!("send {c} T {threshold} V {v} reversed {reversed}");
                assert_eq!(counts(&out), (v, 128), "{what}");
                for n in 0..128u32 {
                    let first = threshold.max(n / 64 * 64);
                    let green = if n >= threshold {
                        first as f32 / 255.0
                    } else {
                        0.0
                    };
                    let y = if n % 2 == 1 { 0.75f32 } else { -0.75 };
                    let (pos, col) = if n < v {
                        (
                            [f(step_x * n as f32 - 1.0), f(-y), f(0.0), f(1.0)],
                            [f(step_c * n as f32), f(green), 0, f(1.0)],
                        )
                    } else {
                        ([POISON; 4], [POISON; 4])
                    };
                    let at = 4 * n as usize;
                    assert_eq!(&positions(&out)[at..at + 4], pos, "{what}: vertex {n}");
                    assert_eq!(&out[&(30, 0)][at..at + 4], col, "{what}: colour {n}");
                }
                for t in 0..128u32 {
                    let at = &indices(&out)[3 * t as usize..3 * t as usize + 3];
                    let want = if t + 2 >= v {
                        [0; 3]
                    } else {
                        [t, t + 1, t + 2]
                    };
                    assert_eq!(at, want, "{what}: slot {t}");
                }
            }
        }
    }
}

// RFC 0014 S8d: LDS and `s_barrier` in the mesh stage. Lane `n` writes its
// thread index to LDS slot `n`, the group barriers, and lane `n` reads slot
// `(n + 1) mod G` into its vertex position `x`: a lowering that dropped the
// barrier or read its own slot would not rotate. The rotation is wider than a
// wave in the join form, so lane `W - 1` reads the first lane of the next wave.

const S_BARRIER: u32 = 0xBF8A_0000;
/// `s_waitcnt lgkmcnt(0)` (the other counters at their maxima).
const S_WAITCNT_LGKM0: u32 = 0xBF8C_C07F;

const fn ds_write_b32(addr: u32, data: u32) -> [u32; 2] {
    [0xD834_0000, addr | data << 8]
}

const fn ds_read_b32(vdst: u32, addr: u32) -> [u32; 2] {
    [0xD8D8_0000, addr | vdst << 24]
}

/// `v21 = (v1 + 1) & mask`, with `mask` an inline constant or a literal.
fn next_lane(mask: u32) -> Vec<u32> {
    let mut w = vec![vop2(37, 21, 129, 1)]; // v_add_nc_u32 v21, 1, v1
    if mask <= 64 {
        w.push(vop2(27, 21, 128 + mask, 21)); // v_and_b32 v21, mask, v21
    } else {
        w.extend([vop2(27, 21, 255, 21), mask]); // v_and_b32 v21, literal, v21
    }
    w
}

/// Write the thread index with `write`, wait and barrier, then read the slot
/// of the next thread (modulo the group) into `v5`.
fn lds_rotate(write: &[u32], mask: u32) -> Vec<u32> {
    let mut w = write.to_vec();
    w.extend([S_WAITCNT_LGKM0, S_BARRIER]);
    w.extend(next_lane(mask));
    w.push(vop2(26, 21, 130, 21)); // v_lshlrev_b32 v21, 2, v21
    w.extend(ds_read_b32(5, 21));
    w.push(S_WAITCNT_LGKM0);
    w
}

/// `v_lshlrev_b32 v20, 2, v1 ; ds_write_b32 v20, v1`: slot `thread index`.
fn write_own_slot() -> Vec<u32> {
    let mut w = vec![vop2(26, 20, 130, 1)];
    w.extend(ds_write_b32(20, 1));
    w
}

/// Vertex `n` at `(float(v5), y, 0, 1)` and primitive `n` as `(n, n+1, n+2)`:
/// `y` is 2.0, or with `first_lane` the float of the wave's first lane's
/// thread index (a `v_readfirstlane_b32`, which makes the program wave-state).
fn rotated_exports(first_lane: bool) -> Vec<u32> {
    let mut w = vec![vop1(6, 2, 256 + 5)]; // v_cvt_f32_u32 v2, v5
    if first_lane {
        w.extend([
            vop1(2, 5, 257),      // v_readfirstlane_b32 s5, v1
            vop1(1, 15, 5),       // v_mov_b32 v15, s5
            vop1(6, 3, 256 + 15), // v_cvt_f32_u32 v3, v15
        ]);
    } else {
        w.push(vop1(1, 3, 244)); // v_mov_b32 v3, 2.0
    }
    w.extend([
        vop1(1, 4, 128),
        vop1(1, 8, 242),
        vop2(37, 9, 129, 1),
        vop2(26, 10, 138, 9),
        vop2(37, 11, 130, 1),
        vop2(26, 12, 148, 11),
        vop2(28, 13, 256 + 1, 10),
        vop2(28, 14, 256 + 13, 12),
    ]);
    exports(&mut w);
    w.push(S_ENDPGM);
    w
}

/// One wave of `mask + 1` lanes: the send, the lane index, the rotation.
fn one_wave_lds_words(mask: u32) -> Vec<u32> {
    let mut w = send();
    w.extend(mbcnt_lo(1, ALL_ONES));
    w.extend(lds_rotate(&write_own_slot(), mask));
    w.extend(rotated_exports(false));
    w
}

/// The join form: the guard, the send, the thread index, the rotation.
fn join_lds_words(wave64: bool, c: u32, write: &[u32], mask: u32, first_lane: bool) -> Vec<u32> {
    let mut w = guard(S_CMP_EQ_U32, c, S_CBRANCH_SCC0);
    w.extend(send());
    w.extend(thread_index(wave64, &wave_index_in_s4(wave64)));
    w.extend(lds_rotate(write, mask));
    w.extend(rotated_exports(first_lane));
    w
}

fn lds_shape(lanes: u32) -> MeshShape {
    MeshShape {
        lds_bytes: 4 * lanes,
        ..group_shape(lanes, lanes, lanes)
    }
}

/// The model of the rotation: vertex `n < V'` is `((n + 1) mod G, y(n), 0, 1)`
/// and the primitives are `group_model`'s.
fn check_rotated(
    out: &Outputs,
    request: (u32, u32),
    shape: MeshShape,
    y: impl Fn(u32) -> f32,
    what: &str,
) {
    let (v, p) = request;
    let lanes = shape.group_size;
    let (mut pos, idx) = group_model(v, p, shape, lanes);
    for n in 0..v.min(shape.max_vertices).min(lanes) {
        pos[4 * n as usize] = f(((n + 1) % lanes) as f32);
        pos[4 * n as usize + 1] = f(y(n));
    }
    let v_want = v.min(shape.max_vertices);
    let p_want = if v_want == 0 {
        0
    } else {
        p.min(shape.max_primitives)
    };
    assert_eq!(counts(out), (v_want, p_want), "{what}: counts");
    let first = |got: &[u32]| got.iter().zip(&pos).position(|(a, b)| a != b);
    assert_eq!(
        first(positions(out)),
        None,
        "{what}: the first position word that differs"
    );
    assert_eq!(indices(out), idx, "{what}: indices");
}

fn workgroup_variables(words: &[u32]) -> usize {
    instructions(words)
        .iter()
        .filter(|(op, a)| *op == 59 && a[2] == 4)
        .count()
}

fn barriers(words: &[u32]) -> usize {
    instructions(words)
        .iter()
        .filter(|(op, _)| *op == 224)
        .count()
}

const LDS_REQUESTS: [(u32, u32); 4] = [(0, 5), (1, 1), (20, 30), (5000, 5000)];

#[test]
fn a_lane_reads_the_next_lanes_value_through_the_barrier() {
    let shape = lds_shape(32);
    let words = one_wave_lds_words(31);
    let module = emit_group(&words, false, io_of, shape, "mesh_lds_one_wave");
    assert_eq!(module.lds_array_bytes, 128);
    assert_eq!(module.required_subgroup_size, None, "lane-local");
    assert_eq!(barriers(&module.words), 1);
    for (v, p) in LDS_REQUESTS {
        let out = run_group(&module, 32, m0(v, p));
        check_rotated(&out, (v, p), shape, |_| 2.0, &format!("V={v} P={p}"));
    }
}

#[test]
fn the_rotation_crosses_the_waves_of_a_group_in_the_join_form() {
    for (wave64, waves) in [(true, 2u32), (false, 4)] {
        let lanes = if wave64 { 128 } else { 32 * waves };
        let shape = lds_shape(lanes);
        for c in 0..waves {
            let words = join_lds_words(wave64, c, &write_own_slot(), lanes - 1, false);
            let what = format!("{waves} waves, wave {c} sends");
            let module = emit_group(
                &words,
                wave64,
                io_of_wave,
                shape,
                &format!("mesh_lds_join_{wave64}_{lanes}_{c}"),
            );
            assert_eq!(module.lds_array_bytes, 4 * lanes, "{what}");
            assert_eq!(module.required_subgroup_size, None, "{what}: lane-local");
            // The join's barrier and the program's.
            assert_eq!(barriers(&module.words), 2, "{what}");
            for (v, p) in LDS_REQUESTS {
                let out = run_group(&module, lanes as usize, m0(v, p));
                check_rotated(&out, (v, p), shape, |_| 2.0, &what);
            }
            // The last lane of the first wave reads the first lane of the
            // second, and the last lane of the group reads lane 0.
            let out = run_group(&module, lanes as usize, m0(lanes, lanes));
            let w = if wave64 { 64 } else { 32 };
            assert_eq!(positions(&out)[4 * (w - 1)], f(w as f32), "{what}");
            assert_eq!(positions(&out)[4 * (lanes as usize - 1)], f(0.0), "{what}");
        }
    }
}

#[test]
fn a_wave_state_group_rotates_through_real_subgroups_in_any_order() {
    for (wave64, waves) in [(true, 2u32), (false, 4)] {
        let width = if wave64 { 64 } else { 32 };
        let lanes = width * waves;
        let shape = lds_shape(lanes);
        let words = join_lds_words(wave64, 1, &write_own_slot(), lanes - 1, true);
        let module = emit_group(
            &words,
            wave64,
            io_of_wave,
            shape,
            &format!("mesh_lds_wave_state_{wave64}"),
        );
        assert_eq!(module.required_subgroup_size, Some(width), "wave-state");
        assert_eq!(module.lds_array_bytes, 4 * lanes);
        for reversed in [false, true] {
            let layout = SubgroupLayout {
                width: width as usize,
                reversed,
            };
            for (v, p) in LDS_REQUESTS {
                let out = eval_mesh_group_subgroups(
                    &module.words,
                    &[m0(v, p)],
                    lanes as usize,
                    &[],
                    POISON,
                    layout,
                );
                check_rotated(
                    &out,
                    (v, p),
                    shape,
                    |n| (n / width * width) as f32,
                    &format!("{waves} waves, reversed {reversed}, V={v} P={p}"),
                );
            }
        }
    }
}

#[test]
fn an_add_tid_write_uses_the_lane_of_the_virtual_wave() {
    // `m0 = wave_index * 256 ; ds_write_addtid_b32 v1`: slot `wave * 64 + lane`
    // is the thread index, so the rotation reads the same values as an
    // explicit address would (the lane is the remainder of the thread index).
    let write = [
        0x8000_0000 | (30 << 23) | (M0 << 16) | ((128 + 8) << 8) | 4, // s_lshl_b32 m0, s4, 8
        0xDAC0_0000,
        1 << 8, // ds_write_addtid_b32 v1
    ];
    let shape = lds_shape(128);
    for c in 0..2 {
        let words = join_lds_words(true, c, &write, 127, false);
        let module = emit_group(
            &words,
            true,
            io_of_wave,
            shape,
            &format!("mesh_lds_addtid_{c}"),
        );
        assert_eq!(module.required_subgroup_size, None, "lane-local");
        for (v, p) in LDS_REQUESTS {
            let out = run_group(&module, 128, m0(v, p));
            check_rotated(&out, (v, p), shape, |_| 2.0, &format!("wave {c} sends"));
        }
    }
}

#[test]
fn a_barrier_alone_declares_no_array_and_reaches_every_wave() {
    // One wave: a barrier between the send and the exports.
    let mut one = prologue();
    one.push(S_BARRIER);
    exports(&mut one);
    one.push(S_ENDPGM);
    let shape = group_shape(32, 32, 32);
    let module = emit_group(&one, false, io_of, shape, "mesh_barrier_one_wave");
    assert_eq!(module.lds_array_bytes, 0);
    assert_eq!(workgroup_variables(&module.words), 0, "no array, no word");
    for (v, p) in [(32, 32), (20, 10), (0, 3)] {
        let out = run_group(&module, 32, m0(v, p));
        check_group(&out, v, p, shape, 32, &format!("V={v} P={p}"));
    }

    // Two wave64s: a barrier after the join, and one before the guard, which
    // every wave reaches.
    let shape = group_shape(128, 128, 128);
    for early in [false, true] {
        let mut w = Vec::new();
        if early {
            w.push(S_BARRIER);
        }
        w.extend(guard(S_CMP_EQ_U32, 1, S_CBRANCH_SCC0));
        w.extend(send());
        w.extend(thread_index(true, &wave_index_in_s4(true)));
        if !early {
            w.push(S_BARRIER);
        }
        w.extend(lane_exports());
        let module = emit_group(
            &w,
            true,
            io_of_wave,
            shape,
            &format!("mesh_barrier_join_{early}"),
        );
        assert_eq!(module.lds_array_bytes, 0);
        assert_eq!(
            workgroup_variables(&module.words),
            1,
            "the join's word only"
        );
        assert_eq!(barriers(&module.words), 2);
        for (v, p) in [(128, 128), (70, 60), (0, 3)] {
            let out = run_group(&module, 128, m0(v, p));
            check_group(
                &out,
                v,
                p,
                shape,
                128,
                &format!("early {early} V={v} P={p}"),
            );
        }
    }
}

#[test]
fn a_barrier_only_some_waves_reach_is_refused_by_its_placement() {
    let shape = group_shape(128, 128, 128);
    let join = |body: Vec<u32>, adjust: fn(&mut Vec<u32>)| {
        let mut w = guard(S_CMP_EQ_U32, 0, S_CBRANCH_SCC0);
        adjust(&mut w);
        w.extend(body);
        w
    };
    let refused = |words: &[u32]| {
        let program = build(words, true);
        let (root, bindings) = root();
        match emit_mesh_root(
            &program,
            &io_of_wave(&program),
            &root,
            &bindings,
            shape,
            MeshOptions::default(),
        ) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            other => panic!("expected a refusal, got {:?}", other.map(|m| m.words.len())),
        }
    };
    // In the send block: only the sending wave arrives.
    let mut in_send = send();
    in_send.push(S_BARRIER);
    in_send.extend(thread_index(true, &wave_index_in_s4(true)));
    in_send.extend(lane_exports());
    let words = join(in_send, |g| {
        *g.last_mut().expect("branch") = S_CBRANCH_SCC0 | 3;
    });
    assert_eq!(refused(&words), "mesh barrier placement");

    // After the join, behind a branch on the wave index: wave 0 skips it.
    let mut skipped = send();
    skipped.extend(thread_index(true, &wave_index_in_s4(true)));
    skipped.extend([
        sopc(S_CMP_EQ_U32, 4, 128), // s_cmp_eq_u32 s4, 0
        S_CBRANCH_SCC1 | 1,         // wave 0 branches over the barrier
        S_BARRIER,
    ]);
    skipped.extend(lane_exports());
    assert_eq!(refused(&join(skipped, |_| {})), "mesh barrier placement");

    // The same branch in a group of one wave is group-uniform and accepted.
    let mut one = send();
    one.extend(mbcnt_lo(1, ALL_ONES));
    one.extend([
        sopc(S_CMP_EQ_U32, 2, 128), // s_cmp_eq_u32 s2, 0 (a root constant)
        S_CBRANCH_SCC1 | 1,
        S_BARRIER,
    ]);
    one.extend(lane_exports());
    emit_group(
        &one,
        false,
        io_of,
        group_shape(32, 32, 32),
        "mesh_barrier_branch",
    );
}

/// Post-dominance is not uniformity (RFC 0014 section 5.9): the loop header
/// below lies on every path, but its `s_cbranch_scc1` on the wave index runs
/// the barrier twice for wave 0 and once for wave 1, so a barrier in a loop
/// body is refused in a group of several waves however it is placed. The
/// same barrier straight-line, and in a loop in a group of one wave (one
/// subgroup, so uniform), are accepted.
#[test]
fn a_barrier_in_a_loop_in_a_multi_wave_group_is_refused_by_its_placement() {
    let shape = MeshShape {
        lds_bytes: 512,
        ..group_shape(128, 128, 128)
    };
    let join_loop = |barrier_at: fn(&mut Vec<u32>)| {
        let mut w = guard(S_CMP_EQ_U32, 0, S_CBRANCH_SCC0);
        w.extend(send());
        w.extend(thread_index(true, &wave_index_in_s4(true)));
        w.extend([sopc(S_CMP_EQ_U32, 4, 128)]); // s_cmp_eq_u32 s4, 0 (the wave index)
        barrier_at(&mut w);
        w.extend(lane_exports());
        w
    };
    // do-while: L: s_barrier; ds_write_b32 v1, v1; s_cbranch_scc1 L.
    let in_loop = join_loop(|w| {
        w.push(S_BARRIER);
        w.extend(ds_write_b32(1, 1));
        w.push(S_CBRANCH_SCC1 | 0xFFFC); // -4 dwords from the next instruction
    });
    let program = build(&in_loop, true);
    let (root, bindings) = root();
    match emit_mesh_root(
        &program,
        &io_of_wave(&program),
        &root,
        &bindings,
        shape,
        MeshOptions::default(),
    ) {
        Err(ShaderError::Unsupported { what, .. }) => {
            assert_eq!(what, "mesh barrier placement")
        }
        other => panic!("expected a refusal, got {:?}", other.map(|m| m.words.len())),
    }

    // The same barrier straight-line (no loop) executes once per invocation.
    let straight = join_loop(|w| {
        w.push(S_BARRIER);
        w.extend(ds_write_b32(1, 1));
    });
    emit_group(
        &straight,
        true,
        io_of_wave,
        shape,
        "mesh_barrier_straight_line",
    );

    // In a group of one wave the loop is uniform: one wave is one subgroup
    // in wave-state mode, and the branch is scalar-uniform in lane-local
    // mode, so every invocation of the group runs the barrier the same
    // number of times.
    let mut one = send();
    one.extend(mbcnt_lo(1, ALL_ONES));
    one.extend([
        sopc(S_CMP_EQ_U32, 2, 128), // s_cmp_eq_u32 s2, 0 (a root constant)
        S_BARRIER,
    ]);
    one.extend(ds_write_b32(1, 1));
    one.push(S_CBRANCH_SCC1 | 0xFFFC);
    one.extend(lane_exports());
    emit_group(
        &one,
        false,
        io_of,
        MeshShape {
            lds_bytes: 128,
            ..group_shape(32, 32, 32)
        },
        "mesh_barrier_loop_one_wave",
    );
}

#[test]
fn the_lds_allocation_comes_from_the_container() {
    let words = one_wave_lds_words(31);
    let with = |lds_bytes| MeshShape {
        lds_bytes,
        ..group_shape(32, 32, 32)
    };
    // No allocation, and one past the console's 64 KiB.
    assert_eq!(refuse(&words, io_of, with(0)), "lds size");
    assert_eq!(refuse(&words, io_of, with(64 * 1024 + 4)), "lds size");
    // An allocation rounds up to a dword; the cap itself is accepted.
    let program = build(&words, false);
    let (root, bindings) = root();
    for (bytes, array) in [(126, 128), (64 * 1024, 64 * 1024)] {
        let module = emit_mesh_root(
            &program,
            &io_of(&program),
            &root,
            &bindings,
            with(bytes),
            MeshOptions::default(),
        )
        .expect("emit");
        assert_eq!(module.lds_array_bytes, array);
    }
}

/// `gfxstage --mesh --lds`'s one-wave program (`gfxstage/meshlds.rs`): the
/// strip of `demo_words` with its red channel read from the slot of the next
/// lane. The demo is the same words; change both.
fn demo_lds_words() -> Vec<u32> {
    let base = demo_words();
    let mut w = base[..4].to_vec();
    w.extend(lds_rotate(&write_own_slot(), 31));
    w.extend(base[4..].iter().map(|&word| {
        if word == vop1(6, 6, 257) {
            vop1(6, 6, 256 + 5)
        } else {
            word
        }
    }));
    w
}

/// The join form of the same: `demo_join_words`' strip over two wave64s.
fn demo_lds_join_words(c: u32) -> Vec<u32> {
    let base = demo_join_words(c);
    let mut w = base[..13].to_vec();
    w.extend(lds_rotate(&write_own_slot(), 127));
    w.extend(base[13..].iter().map(|&word| {
        if word == vop1(6, 6, 257) {
            vop1(6, 6, 256 + 5)
        } else {
            word
        }
    }));
    w
}

#[test]
fn the_lds_demo_programs_match_a_model_of_the_rotated_strips() {
    const NONE: u32 = u32::MAX;
    let root = RootBlock::layout(&[RootShape::Constants(3)], false).expect("root");
    let binding = |dword| SgprBinding::Constant { field: 0, dword };
    let bindings = [(0, binding(0)), (1, binding(1)), (2, binding(2))];
    // (words, wave64, lanes, vertices, primitives, step_x, step_c)
    let one = (demo_lds_words(), false, 32u32, 6u32, 4u32, 0.4f32, 0.2f32);
    let joins = [0, 1].map(|c| {
        (
            demo_lds_join_words(c),
            true,
            128u32,
            128u32,
            128u32,
            2.0f32 / 127.0,
            2.0f32 / 255.0,
        )
    });
    for (case, (words, wave64, lanes, vertices, primitives, step_x, step_c)) in
        std::iter::once(one).chain(joins).enumerate()
    {
        let program = build(&words, wave64);
        let shape = MeshShape {
            lds_bytes: 4 * lanes,
            ..group_shape(lanes, vertices, primitives)
        };
        let module = emit_mesh_root(
            &program,
            &io_of_wave(&program),
            &root,
            &bindings,
            shape,
            MeshOptions { flip_y: true },
        )
        .expect("emit");
        dump_module(&format!("mesh_lds_demo_{case}"), &module.words);
        assert_eq!(module.lds_array_bytes, 4 * lanes);
        // (V, P, cull lane, skip lane): the demo's draws.
        for (v, p, cull, skip) in [
            (vertices, primitives, NONE, NONE),
            (0, primitives, NONE, NONE),
            (vertices, primitives, 2, NONE),
            (vertices - 1, primitives, NONE, NONE),
            (vertices, primitives, NONE, 1),
            (vertices, 2, NONE, NONE),
            (3000, 3000, NONE, NONE),
        ] {
            let out = eval_mesh_group(
                &module.words,
                &[m0(v, p), cull, skip],
                lanes as usize,
                &[],
                POISON,
            );
            let vv = v.min(vertices);
            let pp = if vv == 0 { 0 } else { p.min(primitives) };
            let what = format!("{lanes} lanes V {v} P {p} cull {cull} skip {skip}");
            assert_eq!(counts(&out), (vv, pp), "{what}");
            for n in 0..vertices {
                let (pos, col) = if n < vv {
                    let y = if n % 2 == 1 { 0.75f32 } else { -0.75 };
                    (
                        [f(step_x * n as f32 - 1.0), f(-y), f(0.0), f(1.0)],
                        // The red of the next lane, not the lane's own.
                        [f(step_c * ((n + 1) % lanes) as f32), 0, 0, f(1.0)],
                    )
                } else {
                    ([POISON; 4], [POISON; 4])
                };
                let at = 4 * n as usize;
                assert_eq!(&positions(&out)[at..at + 4], pos, "{what}: vertex {n}");
                assert_eq!(&out[&(30, 0)][at..at + 4], col, "{what}: colour {n}");
            }
            for t in 0..primitives {
                let at = &indices(&out)[3 * t as usize..3 * t as usize + 3];
                if t >= pp {
                    assert_eq!(at, [POISON; 3], "{what}: slot {t} past P'");
                } else if t == cull || t == skip || t + 2 >= vv {
                    assert_eq!(at, [0; 3], "{what}: slot {t}");
                } else {
                    assert_eq!(at, [t, t + 1, t + 2], "{what}: slot {t}");
                }
            }
        }
    }
}

/// A program with no `ds_*` and no `s_barrier` emits the same words whatever
/// (unused) LDS allocation the container declares: the allocation reserves
/// storage only when the program uses it, so S8d does not change the words of
/// the S8a/S8b/S8c programs (the identity is the invariant here).
#[test]
fn an_unused_lds_allocation_changes_no_word() {
    // The S8a one-wave, S8b join and S8c wave-state demo programs; the last
    // reads a fourth root constant (s7, the EXEC region's threshold), so its
    // root block has four dwords where the others have three.
    let binding = |dword| SgprBinding::Constant { field: 0, dword };
    let root3 = RootBlock::layout(&[RootShape::Constants(3)], false).expect("root");
    let bindings3 = [(0, binding(0)), (1, binding(1)), (2, binding(2))];
    let root4 = RootBlock::layout(&[RootShape::Constants(4)], false).expect("root");
    let bindings4 = [
        (0, binding(0)),
        (1, binding(1)),
        (2, binding(2)),
        (7, binding(3)),
    ];
    for (words, wave64, lanes, vertices, primitives, root, bindings) in [
        (demo_words(), false, 32, 6, 4, &root3, &bindings3[..]),
        (
            demo_join_words(1),
            true,
            128,
            128,
            128,
            &root3,
            &bindings3[..],
        ),
        (
            demo_wave_words(1),
            true,
            128,
            128,
            128,
            &root4,
            &bindings4[..],
        ),
    ] {
        let program = build(&words, wave64);
        let emit = |lds_bytes| {
            emit_mesh_root(
                &program,
                &io_of_wave(&program),
                &root,
                &bindings,
                MeshShape {
                    lds_bytes,
                    ..group_shape(lanes, vertices, primitives)
                },
                MeshOptions::default(),
            )
            .expect("emit")
        };
        let none = emit(0);
        let unused = emit(512);
        assert_eq!(none.lds_array_bytes, 0);
        assert_eq!(unused.lds_array_bytes, 0);
        assert_eq!(none.words, unused.words, "{lanes} lanes");
    }
}

/// The compute stage's LDS atomics lower in the mesh stage too (RFC 0014
/// section 5.9): lane 0 alone writes 1 to slot 0 (under an EXEC narrowed by
/// `v_cmpx_eq_u32`, restored before the barrier — an all-lanes plain write
/// would race), the group barriers, and each lane's `ds_add_rtn_u32` of 1
/// returns the old value it observed, so the returned values are the set
/// 1..=32 in some order (the ISA defines no order) and vertex `n`'s position
/// x, read from that return, shows the set.
#[test]
fn a_lane_atomic_add_returns_each_old_value_once() {
    let mut w = send();
    w.extend(mbcnt_lo(1, ALL_ONES));
    w.extend([
        vop1(1, 20, 128),   // v_mov_b32 v20, 0          ; slot 0's byte address
        vop1(1, 21, 129),   // v_mov_b32 v21, 1
        0xBE8C_047E,        // s_mov_b64 s[12:13], exec
        vopc(0xD2, 128, 1), // v_cmpx_eq_u32 exec, 0, v1 ; lane 0 only
    ]);
    w.extend(ds_write_b32(20, 21)); // ds_write_b32 v20, v21 ; LDS[0] = 1, lane 0 only
    w.extend([
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        S_WAITCNT_LGKM0,
        S_BARRIER,
        0xD880_0000,
        0x0500_1514, // ds_add_rtn_u32 v5, v20, v21
        S_WAITCNT_LGKM0,
    ]);
    // The write above stored 1, so the returns are 1..=32; assert that set.
    w.extend(rotated_exports(false));
    let words = w;
    let shape = lds_shape(32);
    let module = emit_group(&words, false, io_of, shape, "mesh_lds_atomic");
    assert_eq!(module.lds_array_bytes, 128);
    let out = run_group(&module, 32, m0(32, 32));
    assert_eq!(counts(&out), (32, 32));
    let mut xs: Vec<u32> = (0..32).map(|n| positions(&out)[4 * n as usize]).collect();
    xs.sort_unstable();
    let want: Vec<u32> = (1..=32u32).map(|n| f(n as f32)).collect();
    assert_eq!(xs, want, "the returned old values, sorted");
}

#[test]
fn lds_waitcnt_lgkmcnt_without_barrier_emits_subgroup_barrier() {
    // Issue #311: a single-wave mesh shader writing LDS, waiting with
    // `s_waitcnt lgkmcnt(0)` (no `s_barrier`), and reading the next lane's slot
    // emits OpControlBarrier(Subgroup, Workgroup, AcquireRelease|WorkgroupMemory)
    // and requests the wave width (32).
    let mut w = send();
    w.extend(mbcnt_lo(1, ALL_ONES));
    w.extend(write_own_slot());
    w.push(S_WAITCNT_LGKM0);
    w.extend(next_lane(31));
    w.push(vop2(26, 21, 130, 21)); // v_lshlrev_b32 v21, 2, v21
    w.extend(ds_read_b32(5, 21));
    w.push(S_WAITCNT_LGKM0);
    w.extend(rotated_exports(false));

    let shape = lds_shape(32);
    let module = emit_group(&w, false, io_of, shape, "mesh_lds_waitcnt_lgkm0");
    validate_vulkan_spirv("mesh_lds_waitcnt_lgkm0", &module.words);
    assert_eq!(module.lds_array_bytes, 128);
    assert_eq!(
        module.required_subgroup_size,
        Some(32),
        "subgroup LDS wait barrier pins the wave width"
    );
    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21);
    let control_barriers: Vec<Vec<u32>> = insts
        .iter()
        .filter(|(op, _)| *op == OP_CONTROL_BARRIER)
        .map(|(_, ops)| {
            ops.iter()
                .map(|&id| u32_constant_value(&insts, u32_type, id))
                .collect()
        })
        .collect();
    assert_eq!(
        control_barriers,
        [[SCOPE_SUBGROUP, SCOPE_WORKGROUP, 0x108]],
        "exactly one subgroup WorkgroupMemory AcquireRelease barrier (trailing read wait skipped)"
    );
    let out = run_group(&module, 32, m0(32, 32));
    check_rotated(&out, (32, 32), shape, |_| 2.0, "waitcnt lgkmcnt(0)");
}

// ---- RFC 0014 section 5.4, late election (#362): a guard block after the
// entry elects the sending wave on an empty-EXEC branch over a thread-index
// equality. Lane `n` of wave `w` has thread index `w * 64 + n` (the `v_mbcnt`
// pair plus the wave field shifted left by 6, in the guard block). The guard
// saves the full EXEC, compares the thread index equal to a constant `c`
// (which narrows EXEC to thread `c` alone), and branches on empty EXEC to
// the join; the elected wave alone falls into the send block, which sends
// the counts and holds a channel-less `exp pos0` and one single-dword
// `exp prim` (the word `(0, 1, 2)`) before the join. The join restores EXEC,
// and every lane then exports its vertex and parameter after the join (no
// primitive export there, so the arm primitive is the only store to its
// slot). The model is RFC 0014 sections 5.4 to 5.6 with the arm's semantics
// kept: slot `c` holds `(0, 1, 2)` (culled to `(0, 0, 0)` when `2 >= V'`),
// every other primitive slot below `P'` is the culled initialisation.

const S_CBRANCH_EXECZ: u32 = 0xBF88_0000;
const S_BRANCH: u32 = 0xBF82_0000;

const fn sop2_lshl_b32(sdst: u32, ssrc0: u32, amt: u32) -> u32 {
    0x8000_0000 | (30 << 23) | (sdst << 16) | ((128 + amt) << 8) | ssrc0
}

/// One EXEC-greater prefix region: `vcc = lane > t`, saveexec of it, branch
/// over a dummy move on empty EXEC, then restore the saved (full) EXEC.
fn late_exec_gt(t: u32) -> Vec<u32> {
    vec![
        vopc(0xC4, 128 + t, 1), // v_cmp_gt_u32 vcc, t, v1
        sop1(0x24, 12, 106),    // s_and_saveexec_b64 s[12:13], vcc
        S_CBRANCH_EXECZ | 1,    // over the dummy
        vop1(1, 15, 133),       // v_mov_b32 v15, 5
        sop1(4, 126, 12),       // s_mov_b64 exec, s[12:13]
    ]
}

struct LateOpts {
    prefix: u32,
    elected: u32,
    lane_cmp: bool,
    ne_cmp: bool,
    saveexec_cmp: bool,
    arm_pos_en: u32,
    arm_prim_count: u32,
    arm_restore: bool,
    arm_param: bool,
    entry_exp: bool,
    extra_pred: bool,
    loop_join: bool,
    unrestored: bool,
    second_send: bool,
    /// A wave-index prefix branch to the block after the join:
    /// `(wave, branch_on_one)` -- the named wave's complement (or the wave
    /// itself, when `branch_on_one`) bypasses the guard and the join.
    skip_wave: Option<(u32, bool)>,
    narrowed_zero: bool,
    execnz: bool,
    masked_base: bool,
    lo_only: bool,
    sdwa_tid: bool,
}

fn late_default() -> LateOpts {
    LateOpts {
        prefix: 0,
        elected: 0,
        lane_cmp: false,
        ne_cmp: false,
        saveexec_cmp: false,
        arm_pos_en: 0,
        arm_prim_count: 1,
        arm_restore: false,
        arm_param: false,
        entry_exp: false,
        extra_pred: false,
        loop_join: false,
        unrestored: false,
        second_send: false,
        skip_wave: None,
        narrowed_zero: false,
        execnz: false,
        masked_base: false,
        lo_only: false,
        sdwa_tid: false,
    }
}

fn late_words(o: &LateOpts) -> Vec<u32> {
    // Entry: the lane index, then the prefix guards, then a branch to the
    // guard block.
    let mut entry = Vec::new();
    if o.narrowed_zero {
        // Save the full EXEC, narrow EXEC to nothing (lane v5's input is 0
        // in the interpreter runs; the point is the move is *under* a
        // narrowed EXEC), move zero into v21 there, restore EXEC, then the
        // lane count with v21 as its addend.
        entry.push(sop1(0x24, 12, 126)); // s_and_saveexec_b64 s[12:13], exec
        entry.push(vopc(0xD4, 128, 5)); // v_cmpx_gt_u32 0, v5
        entry.push(vop1(1, 21, 128)); // v_mov_b32 v21, 0 (under narrowed EXEC)
        entry.push(sop1(4, 126, 12)); // s_mov_b64 exec, s[12:13]
        entry.push(0xD765_0001); // v_mbcnt_lo_u32_b32 v1, -1, v21
        entry.push((277 << 9) | 193);
    } else {
        entry.extend(mbcnt_lo(1, ALL_ONES));
    }
    if !o.lo_only {
        entry.extend([0xD766_0001, (257 << 9) | 193]); // v_mbcnt_hi_u32_b32 v1, -1, v1
    }
    if o.entry_exp {
        entry.extend(exp_inst(12, 0xF, [1, 1, 1, 1], false));
    }
    if o.unrestored {
        // The EXEC-greater region without its restore: EXEC stays narrowed.
        entry.push(vopc(0xC4, 128 + 5, 1));
        entry.push(sop1(0x24, 12, 106));
        entry.push(S_CBRANCH_EXECZ | 1);
        entry.push(vop1(1, 15, 133));
    } else {
        match o.prefix {
            1 => {
                // A workgroup-uniform scalar compare guard on the root
                // constant in s2 (every wave sees the same value): branch
                // over a dummy scalar move either way.
                entry.push(sopc(S_CMP_EQ_U32, 2, 128)); // s_cmp_eq_u32 s2, 0
                entry.push(S_CBRANCH_SCC1 | 1);
                entry.push(sop1(3, 9, 135)); // s_mov_b32 s9, 7
            }
            2 => entry.extend(late_exec_gt(5)),
            3 => {
                for t in [5, 20, 40] {
                    entry.extend(late_exec_gt(t));
                }
            }
            4 => {
                // A thread-index prefix diamond: the thread index in v19
                // against the runtime threshold in s1, behind a saved
                // EXEC; a whole wave whose compare is empty everywhere
                // branches over the dummy move, both arms reconverge at
                // the restore, upstream of the guard block, with EXEC
                // full again. Needs the two-constant root (wave_root).
                entry.extend([
                    sop2_bfe(4, 3),
                    0x0004_0018,
                    sop2_lshl_b32(5, 4, 6),
                    vop1(1, 17, 5),
                    vop2(37, 19, 256 + 17, 1), // v19 = thread index
                    vopc(0xC4, 1, 19),         // v_cmp_gt_u32 vcc, s1, v19
                    sop1(0x24, 12, 106),       // s_and_saveexec_b64 s[12:13], vcc
                    S_CBRANCH_EXECZ | 1,       // over the dummy (whole-wave empty)
                    vop1(1, 15, 133),          // v_mov_b32 v15, 5
                    sop1(4, 126, 12),          // s_mov_b64 exec, s[12:13]
                ]);
            }
            _ => {}
        }
    }
    // To the guard block (offset 0: the next block), or -- for the
    // two-predecessor refusal -- a branch to the later block that jumps
    // straight to the send block, filled in below, or -- for the
    // skipping-prefix refusal -- a wave-index branch to the block after
    // the join, also filled in below.
    let entry_branch_at = entry.len();
    let mut skip_branch: Option<(usize, u32)> = None;
    if let Some((wave, on_one)) = o.skip_wave {
        entry.push(sop2_bfe(4, 3));
        entry.push(0x0004_0018);
        entry.push(sopc(S_CMP_EQ_U32, 4, 128 + wave));
        let at = entry.len();
        entry.push(0);
        skip_branch = Some((
            at,
            if on_one {
                S_CBRANCH_SCC1
            } else {
                0xBF84_0000 // s_cbranch_scc0
            },
        ));
    } else if o.extra_pred {
        entry.push(sopc(S_CMP_EQ_U32, 2, 2));
        entry.push(0);
    } else {
        entry.push(S_BRANCH);
    }

    // The guard block: save the full EXEC, the thread index in v19 (`wave
    // << 6` in v17 plus the lane), the arm primitive word in v14, the
    // equality compare into EXEC, and the empty-EXEC branch to the join.
    let mut guard = vec![sop1(0x24, 20, 126)]; // s_and_saveexec_b64 s[20:21], exec
    if o.masked_base {
        // The masked wave field (wave << 24) shifted down by 24 - 6 is
        // directly the base `wave << 6`.
        guard.extend([
            0x8000_0000 | (0x0E << 23) | (5 << 16) | (255 << 8) | 3, // s_and_b32 s5, s3, lit
            0x0F00_0000,
            vop1(1, 17, 5),             // v_mov_b32 v17, s5
            vop2(22, 17, 128 + 18, 17), // v_lshrrev_b32 v17, 18, v17
        ]);
    } else {
        guard.extend([
            sop2_bfe(4, 3),
            0x0004_0018,            // s_bfe_u32 s4, s3, bits 27:24
            sop2_lshl_b32(5, 4, 6), // s_lshl_b32 s5, s4, 6
            vop1(1, 17, 5),         // v_mov_b32 v17, s5
        ]);
    }
    if o.sdwa_tid {
        // v_add_nc_u32_sdwa v19, v17, v1 with src0_sel BYTE_1 (the wave
        // base's second byte: both bases 0 and 64 select to zero), src1
        // and dst the full dword, dst_unused PAD.
        guard.extend([0x4A26_02F9, 0x0601_0611]);
    } else {
        guard.push(vop2(37, 19, 256 + 17, 1)); // v_add_nc_u32 v19, v17, v1
    }
    guard.extend([
        vop1(1, 14, 255),
        0x0020_0400, // v_mov_b32 v14, (0, 1, 2) as 9-bit indices
    ]);
    let cmp_reg = if o.lane_cmp { 1 } else { 19 };
    let cmp_op = if o.saveexec_cmp {
        0xC2 // v_cmp_eq_u32
    } else if o.ne_cmp {
        0xD5 // v_cmpx_ne_u32
    } else {
        0xD2 // v_cmpx_eq_u32
    };
    if o.elected <= 64 {
        guard.push(vopc(cmp_op, 128 + o.elected, cmp_reg));
    } else {
        guard.push(vopc(cmp_op, 255, cmp_reg));
        guard.push(o.elected);
    }
    if o.saveexec_cmp {
        guard.push(sop1(0x24, 22, 106)); // s_and_saveexec_b64 s[22:23], vcc
    }
    let branch_at = guard.len();
    guard.push(0); // the empty-EXEC branch, filled once the send block is built

    // The send block: the counts through a plain scalar copy, the send, and
    // the arm exports.
    let mut sendb = vec![sop1(3, M0, 2), sendmsg(9)];
    sendb.extend(exp_inst(12, o.arm_pos_en, [19, 19, 19, 19], false));
    if o.arm_restore {
        sendb.push(sop1(4, 126, 20)); // s_mov_b64 exec, s[20:21]: full EXEC in the arm
    }
    for _ in 0..o.arm_prim_count {
        sendb.extend(exp_inst(20, 0x1, [14, 0, 0, 0], false));
    }
    if o.arm_param {
        sendb.extend(exp_inst(32, 0xF, [2, 3, 4, 8], false));
    }
    if o.second_send {
        sendb.push(sendmsg(9));
    }

    // The join block: restore EXEC, put the thread index back in v1, and
    // export each lane's vertex and parameter.
    let mut join = vec![
        sop1(4, 126, 20), // s_mov_b64 exec, s[20:21]
        vop1(1, 1, 256 + 19),
        vop1(6, 2, 257),
        vop1(1, 3, 244),
        vop1(1, 4, 128),
        vop1(1, 8, 242),
    ];
    join.extend(exp_inst(12, 0xF, [2, 3, 4, 8], false));
    join.extend(exp_inst(32, 0xF, [2, 3, 4, 8], false));

    let guard_start = entry.len();
    let mut tail: Vec<u32> = Vec::new();
    if o.execnz {
        // The inverted branch: `s_cbranch_execnz` taken (non-empty EXEC)
        // to the send block, which sits after the join in the code; the
        // join falls through from the guard and branches over the send
        // block to the end, and the send block branches back to the join.
        guard[branch_at] = 0xBF89_0000 | (join.len() as u32 + 1); // s_cbranch_execnz
        join.push(S_BRANCH | (sendb.len() as u32 + 1));
        let join_start = guard_start + guard.len();
        let send_start = join_start + join.len();
        let back = join_start as i32 - (send_start + sendb.len() + 1) as i32;
        sendb.push(S_BRANCH | u32::from(back as u16));
        tail.push(S_ENDPGM);
    } else {
        guard[branch_at] = S_CBRANCH_EXECZ | sendb.len() as u32;
        let send_start = guard_start + guard.len();
        let join_start = send_start + sendb.len();
        if o.loop_join {
            join.push(sopc(S_CMP_EQ_U32, 2, 2));
            let branch_index = (join_start + join.len()) as i32;
            let offset = guard_start as i32 - (branch_index + 1);
            join.push(S_CBRANCH_SCC1 | u32::from(offset as u16));
            join.push(S_ENDPGM);
        } else if o.extra_pred {
            // The join branches over the extra block to the end; the extra
            // block (reachable only from the entry) branches back to the send
            // block, giving it a second predecessor with no cycle.
            join.push(S_BRANCH | 2);
            let y_start = join_start + join.len();
            entry[entry_branch_at + 1] = S_CBRANCH_SCC1 | (y_start - (entry_branch_at + 2)) as u32;
            let mut y = vec![sopc(S_CMP_EQ_U32, 2, 2)];
            let offset = send_start as i32 - (y_start + 2) as i32;
            y.push(S_CBRANCH_SCC1 | u32::from(offset as u16));
            tail.extend(y);
            tail.push(S_ENDPGM);
        } else if o.skip_wave.is_some() {
            // The join falls through to the after block in the tail.
            tail.push(S_ENDPGM);
        } else {
            join.push(S_ENDPGM);
        }
        if let Some((at, base)) = skip_branch {
            let after_start = join_start + join.len();
            entry[at] = base | (after_start - (at + 1)) as u32;
        }
    }
    let mut w = entry;
    w.extend(guard);
    if o.execnz {
        w.extend(join);
        w.extend(sendb);
    } else {
        w.extend(sendb);
        w.extend(join);
    }
    w.extend(tail);
    w
}

fn emit_late(words: &[u32], tag: &str) -> SpirvModule {
    let program = build(words, true);
    let (root, bindings) = root();
    let module = emit_mesh_root(
        &program,
        &io_of_wave(&program),
        &root,
        &bindings,
        group_shape(128, 128, 128),
        MeshOptions::default(),
    )
    .expect("late emit");
    dump_module(tag, &module.words);
    module
}

fn refuse_late(words: &[u32]) -> &'static str {
    let program = build(words, true);
    let (root, bindings) = root();
    match emit_mesh_root(
        &program,
        &io_of_wave(&program),
        &root,
        &bindings,
        group_shape(128, 128, 128),
        MeshOptions::default(),
    ) {
        Err(ShaderError::Unsupported { what, .. }) => what,
        other => panic!("expected a refusal, got {:?}", other.map(|m| m.words.len())),
    }
}

fn check_late_run(
    module: &SpirvModule,
    elected: u32,
    v: u32,
    p: u32,
    layout: SubgroupLayout,
    what: &str,
) {
    check_late_run_roots(module, elected, v, p, layout, &[m0(v, p)], what);
}

fn check_late_run_roots(
    module: &SpirvModule,
    elected: u32,
    v: u32,
    p: u32,
    layout: SubgroupLayout,
    roots: &[u32],
    what: &str,
) {
    let out = eval_mesh_group_subgroups(&module.words, roots, 128, &[], POISON, layout);
    let vv = v.min(128);
    let pp = if vv == 0 { 0 } else { p.min(128) };
    assert_eq!(counts(&out), (vv, pp), "{what}: counts");
    let mut pos = vec![POISON; 128 * 4];
    for n in 0..vv.min(128) as usize {
        pos[n * 4..n * 4 + 4].copy_from_slice(&[f(n as f32), f(2.0), f(0.0), f(1.0)]);
    }
    assert_eq!(positions(&out), pos, "{what}: positions");
    assert_eq!(out[&(30, 0)], pos, "{what}: param0");
    let mut idx = vec![POISON; 128 * 3];
    for slot in 0..pp as usize {
        let tri = if slot as u32 == elected && vv > 2 {
            [0, 1, 2]
        } else {
            [0; 3]
        };
        idx[slot * 3..slot * 3 + 3].copy_from_slice(&tri);
    }
    assert_eq!(indices(&out), idx, "{what}: indices");
}

#[test]
fn a_late_guard_elects_exactly_one_wave_whichever_constant_it_tests() {
    let mut cases: Vec<(String, LateOpts)> = Vec::new();
    for elected in [0, 64, 70] {
        let mut o = late_default();
        o.elected = elected;
        cases.push((format!("c={elected}"), o));
    }
    let mut scalar = late_default();
    scalar.prefix = 1;
    cases.push(("scalar prefix".into(), scalar));
    let mut exec_gt = late_default();
    exec_gt.prefix = 2;
    exec_gt.elected = 64;
    cases.push(("exec-greater prefix, wave 1".into(), exec_gt));
    let mut chain = late_default();
    chain.prefix = 3;
    chain.elected = 70;
    cases.push(("lane-mask chain prefix".into(), chain));
    let mut saveexec = late_default();
    saveexec.saveexec_cmp = true;
    cases.push(("saveexec compare form".into(), saveexec));
    let mut execnz = late_default();
    execnz.execnz = true;
    cases.push(("execnz branch form".into(), execnz));
    let mut masked = late_default();
    masked.masked_base = true;
    masked.elected = 64;
    cases.push(("masked-field base form".into(), masked));

    for (case, (name, o)) in cases.iter().enumerate() {
        let words = late_words(o);
        let module = emit_late(&words, &format!("mesh_late_elected_{case}"));
        assert_eq!(module.required_subgroup_size, Some(64), "{name}");
        barrier_then_set_outputs(&module.words);
        for (v, p) in [
            (128u32, 128u32),
            (70, 60),
            (3, 2),
            (2, 2),
            (0, 5),
            (5000, 5000),
        ] {
            check_late_run(
                &module,
                o.elected,
                v,
                p,
                ascending(64),
                &format!("{name} V {v} P {p}"),
            );
        }
        // The subgroups in reverse order give the same slots: the elected
        // wave is a subgroup, not an invocation range.
        check_late_run(
            &module,
            o.elected,
            128,
            128,
            SubgroupLayout {
                width: 64,
                reversed: true,
            },
            &format!("{name} reversed"),
        );
    }
}

/// The prefix diamond of the synthetic mesh shape: `s_cbranch_execz` after a
/// lane compare of the thread index against a runtime-loaded threshold
/// (root constant `s1`). At a threshold at or past the group size no lane
/// of any wave is above it, a whole wave's EXEC is empty and the branch
/// is taken over the region; at a small threshold it is not. Both arms
/// reconverge at the EXEC restore upstream of the guard, so the join is
/// on every path and the program translates and reads back exactly.
/// Root constants are `(m0, threshold)`: `wave_root` binds s2 and s1.
#[test]
fn a_prefix_diamond_empty_for_a_whole_wave_still_elects_late() {
    for elected in [0, 70] {
        let mut o = late_default();
        o.prefix = 4;
        o.elected = elected;
        let words = late_words(&o);
        let program = build(&words, true);
        let (root, bindings) = wave_root();
        let module = emit_mesh_root(
            &program,
            &io_of_wave(&program),
            &root,
            &bindings,
            group_shape(128, 128, 128),
            MeshOptions::default(),
        )
        .expect("prefix diamond emit");
        dump_module(
            &format!("mesh_late_prefix_diamond_{elected}"),
            &module.words,
        );
        assert_eq!(module.required_subgroup_size, Some(64));
        barrier_then_set_outputs(&module.words);
        // Threshold 200: no lane is above it in any wave (the execz arm).
        // Threshold 10: lanes above it in both waves (the region runs).
        // Threshold 70: wave 0's lanes are all at or below it, wave 1's
        // above -- one wave takes the arm, the other does not.
        for threshold in [200, 10, 70] {
            for (v, p) in [(128u32, 128u32), (70, 60), (3, 2), (0, 5)] {
                check_late_run_roots(
                    &module,
                    elected,
                    v,
                    p,
                    ascending(64),
                    &[m0(v, p), threshold],
                    &format!("c {elected} T {threshold} V {v} P {p}"),
                );
            }
        }
    }
}

#[test]
fn unproven_late_elections_and_arm_exports_are_refused_by_name() {
    let refused = |o: &LateOpts| refuse_late(&late_words(o));
    let mut lane = late_default();
    lane.lane_cmp = true;
    assert_eq!(refused(&lane), "mesh alloc request placement", "lane only");
    let mut ne = late_default();
    ne.ne_cmp = true;
    assert_eq!(refused(&ne), "mesh alloc request placement", "not equal");
    let mut beyond = late_default();
    beyond.elected = 128;
    assert_eq!(
        refused(&beyond),
        "mesh alloc request placement",
        "no thread has it"
    );
    let mut unrestored = late_default();
    unrestored.unrestored = true;
    assert_eq!(
        refused(&unrestored),
        "mesh alloc request placement",
        "exec not full"
    );
    let mut in_loop = late_default();
    in_loop.loop_join = true;
    assert_eq!(
        refused(&in_loop),
        "mesh alloc request placement",
        "guard in a loop"
    );
    let mut extra_pred = late_default();
    extra_pred.extra_pred = true;
    assert_eq!(
        refused(&extra_pred),
        "mesh alloc request placement",
        "send block with two predecessors"
    );
    let mut twice = late_default();
    twice.second_send = true;
    assert_eq!(refused(&twice), "mesh alloc request twice", "two sends");
    let mut dominating = late_default();
    dominating.entry_exp = true;
    assert_eq!(
        refused(&dominating),
        "mesh export before alloc request",
        "export dominating the send"
    );
    let mut arm_pos = late_default();
    arm_pos.arm_pos_en = 0xF;
    assert_eq!(refused(&arm_pos), "mesh arm export", "channeled arm pos");
    let mut arm_two = late_default();
    arm_two.arm_prim_count = 2;
    assert_eq!(refused(&arm_two), "mesh arm export", "two arm prims");
    let mut arm_param = late_default();
    arm_param.arm_param = true;
    assert_eq!(refused(&arm_param), "mesh arm export", "arm param");
    let mut arm_restore = late_default();
    arm_restore.arm_restore = true;
    assert_eq!(
        refused(&arm_restore),
        "mesh arm export",
        "exec restored in the arm"
    );
    // A wave-index prefix branch to after the join lets whole waves skip
    // the guard and the join: the barrier and counts set there would run
    // in only some waves.
    let mut skip_other = late_default();
    skip_other.skip_wave = Some((0, false)); // wave 1 branches past the join
    assert_eq!(
        refused(&skip_other),
        "mesh alloc request placement",
        "wave 1 skips the join, c = 0"
    );
    let mut skip_first = late_default();
    skip_first.elected = 70;
    skip_first.skip_wave = Some((1, false)); // wave 0 branches past the join
    assert_eq!(
        refused(&skip_first),
        "mesh alloc request placement",
        "wave 0 skips the join, c = 70"
    );
    let mut skip_sender = late_default();
    skip_sender.elected = 70;
    skip_sender.skip_wave = Some((1, true)); // the sending wave itself skips
    assert_eq!(
        refused(&skip_sender),
        "mesh alloc request placement",
        "sending wave skips the join"
    );
    let mut narrowed_zero = late_default();
    narrowed_zero.narrowed_zero = true;
    assert_eq!(
        refused(&narrowed_zero),
        "mesh alloc request placement",
        "mbcnt addend zeroed under a narrowed exec"
    );
    let mut lo_only = late_default();
    lo_only.lo_only = true;
    lo_only.elected = 32;
    assert_eq!(
        refused(&lo_only),
        "mesh alloc request placement",
        "wave64 low count alone is not the lane"
    );
    let mut sdwa_tid = late_default();
    sdwa_tid.sdwa_tid = true;
    assert_eq!(
        refused(&sdwa_tid),
        "mesh alloc request placement",
        "sdwa byte select on the wave base"
    );
}

// ---- #378: a mesh barrier inside the late-elected allocation region ----
//
// The synthetic mesh shape of design section 1, hand-encoded class for class: a
// two-wave64 group (wave-state, 128 threads). The preheader computes the
// lane (`v_mbcnt` pair) and the thread index in `v0`, and builds the arm
// primitive word `(thread, thread + 1,
// thread + 2)` in `v14`; a wave-uniform prefix diamond reconverges at the
// guard `G`, each arm saving the full EXEC pair itself so G's saved-pair
// phi `P` (both dwords, asserted below) restores EXEC at inst 0. `G` then
// runs insts 1-12 (scalar compares and `s_cselect_b64 <pair>, exec, 0`
// results ORed into a mask pair with `s_or_b64`), a `v_cndmask` on that
// pair, a `v_readfirstlane`, an `s_and`/`s_cmp` gate compare against the
// gate wave in `s1`, saves EXEC again at inst 17, takes the gate pair
// `Q` at inst 18, two `v_cndmask` count halves on `Q`, `s_xor_b64 R, Q,
// -1`, two `v_readfirstlane` count halves, the thread-index equality
// into EXEC and `s_cbranch_execz` to the join. `S` packs the counts into
// M0, forms `VCC = EXEC & ~Q`, sends, and branches on VCC to the join or
// falls through to `B`: `s_barrier`, a channel-less `exp pos0`, the one
// `exp prim`, and a jump to `J`, which restores EXEC, holds the program's
// own `s_barrier`, and exports each lane's vertex and parameter. Roots
// are `(m0, gate_wave)` through `wave_root` (s2 and s1).

const fn bsop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | op << 23 | sdst << 16 | ssrc1 << 8 | ssrc0
}

const fn bvop3(op: u32, vdst: u32, src: [u32; 3]) -> [u32; 2] {
    [
        0xD400_0000 | op << 16 | vdst,
        src[2] << 18 | src[1] << 9 | src[0],
    ]
}

const S_CBRANCH_VCCNZ: u32 = 0xBF87_0000;

struct BFormOpts {
    elected: u32,
    /// Thread-index form in the preheader: 0 = `v_lshl_add_u32` of the
    /// scalar extracted index, 1 = of a VGPR copy of it, 2 =
    /// `v_add_lshl_u32` with shift 0, 3 = `v_lshl_add_u32` of the index
    /// plus a proven-zero addend, 4 = `v_lshl_add_u32` of the masked
    /// field shifted down (refused).
    form: u32,
    cull_word: bool,
    prim_in_s: bool,
    barrier_in_s: bool,
    b_barrier_count: u32,
    j_barrier: bool,
    exec_write_s: bool,
    exec_write_b: bool,
    exec_write_b_after_prim: bool,
    s_branch_execz: bool,
    b_via_k: bool,
    lds_in_j: bool,
    sload_in_j: bool,
    bufload_in_j: bool,
    end_before_j: bool,
    loop_b: bool,
    arm_pos_en: u32,
}

fn bform_default() -> BFormOpts {
    BFormOpts {
        elected: 70,
        form: 0,
        cull_word: false,
        prim_in_s: false,
        barrier_in_s: false,
        b_barrier_count: 1,
        j_barrier: true,
        exec_write_s: false,
        exec_write_b: false,
        exec_write_b_after_prim: false,
        s_branch_execz: false,
        b_via_k: false,
        lds_in_j: false,
        sload_in_j: false,
        bufload_in_j: false,
        end_before_j: false,
        loop_b: false,
        arm_pos_en: 0,
    }
}

/// Block positions in `bform_words`' machine order (no `K`/`L` variants):
/// A0 = 0, A2 = 1, A1 = 2, G = 3, S = 4, B = 5, J = 6.
fn bform_words(o: &BFormOpts) -> Vec<u32> {
    let mut blocks: Vec<Vec<u32>> = Vec::new();
    let mut patches: Vec<(usize, usize, u32, usize)> = Vec::new();
    let branch = |blocks: &mut Vec<Vec<u32>>,
                  patches: &mut Vec<(usize, usize, u32, usize)>,
                  w: &mut Vec<u32>,
                  base: u32,
                  target: usize| {
        patches.push((blocks.len(), w.len(), base, target));
        w.push(base);
    };

    // A0 (entry/preheader): lane, thread index, the arm primitive word,
    // the counts' high bits and count source, then the
    // prefix branch on `wave == gate_wave` to A1 (falling through to A2).
    let mut a0 = Vec::new();
    a0.extend(mbcnt_lo(1, ALL_ONES));
    a0.extend([0xD766_0001, (257 << 9) | 193]); // v_mbcnt_hi v1, -1, v1
    a0.push(sop2_bfe(4, 3));
    a0.push(0x0004_0018); // s_bfe_u32 s4, s3, bits 27:24 (extracted index)
    match o.form {
        1 => {
            a0.push(vop1(1, 18, 4)); // v_mov_b32 v18, s4 (VGPR copy)
            a0.extend(bvop3(0x346, 0, [274, 134, 257])); // v_lshl_add v0, v18, 6, v1
        }
        2 => {
            a0.push(sop2_lshl_b32(5, 4, 6)); // s_lshl_b32 s5, s4, 6 (wave base)
            a0.push(vop1(1, 17, 5)); // v_mov_b32 v17, s5
            a0.extend(bvop3(0x347, 0, [273, 257, 128])); // v_add_lshl v0, v17, v1, 0
        }
        3 => {
            a0.push(vop1(1, 18, 4)); // v_mov_b32 v18, s4
            a0.push(vop1(1, 21, 128)); // v_mov_b32 v21, 0
            a0.push(vop2(37, 18, 274, 21)); // v_add_nc v18, v18, v21
            a0.extend(bvop3(0x346, 0, [274, 134, 257])); // v_lshl_add v0, v18, 6, v1
        }
        4 => {
            a0.extend([bsop2(0x0E, 5, 3, 255), 0x0F00_0000]); // s_and s5, s3, masked field
            a0.push(bsop2(0x20, 5, 5, 146)); // s_lshr s5, s5, 18 (the base, not the index)
            a0.extend(bvop3(0x346, 0, [5, 134, 257])); // v_lshl_add v0, s5, 6, v1
        }
        _ => {
            a0.extend(bvop3(0x346, 0, [4, 134, 257])); // v_lshl_add v0, s4, 6, v1
        }
    }
    a0.extend([
        vop2(37, 9, 129, 0),   // v9 = 1 + v0
        vop2(26, 10, 138, 9),  // v10 = v9 << 10
        vop2(37, 11, 130, 0),  // v11 = 2 + v0
        vop2(26, 12, 148, 11), // v12 = v11 << 20
        vop2(28, 13, 256, 10), // v13 = v0 | v10
        vop2(28, 14, 269, 12), // v14 = v13 | v12 (the arm primitive word)
    ]);
    if o.cull_word {
        a0.extend([vop1(1, 15, 255), 0x8000_0000]); // v15 = bit 31
        a0.push(vop2(28, 14, 270, 15)); // v14 |= v15
    }
    a0.extend([bsop2(0x0E, 11, 2, 255), 0xFFFF_F000]); // s11 = s2 & ~0x3FF
    a0.push(vop1(1, 18, 2)); // v18 = s2 (the count source)
    a0.push(sopc(S_CMP_EQ_U32, 4, 1)); // s_cmp_eq_u32 s4, s1
    branch(&mut blocks, &mut patches, &mut a0, S_CBRANCH_SCC1, 2);
    blocks.push(a0);

    // A2 (fall-through prefix arm) and A1 (taken prefix arm): each arm
    // saves the full EXEC into s[20:21] itself, so G's pair `P` is a real
    // phi of two distinct definitions (asserted in the test), the way the
    // shader's reconverged prefix hands it over.
    let mut a2: Vec<u32> = if o.end_before_j {
        vec![vop1(1, 15, 134), S_ENDPGM] // this arm ends the program, past J
    } else {
        vec![sop1(0x24, 20, 126)] // s_and_saveexec_b64 s[20:21], exec
    };
    if !o.end_before_j {
        branch(&mut blocks, &mut patches, &mut a2, S_BRANCH, 3);
    }
    blocks.push(a2);
    let mut a1 = vec![sop1(0x24, 20, 126)]; // s_and_saveexec_b64 s[20:21], exec
    branch(&mut blocks, &mut patches, &mut a1, S_BRANCH, 3);
    blocks.push(a1);

    // G: insts 0..25 of design section 1 (inst 25 is the exit branch).
    let mut g: Vec<u32> = vec![sop1(4, 126, 20)]; // 0: s_mov_b64 exec, P
    for sel in 0..4 {
        g.push(sopc(S_CMP_EQ_U32, 4, 4)); // scalar compare (always true)
        let dst = [24, 28, 30, 12][sel];
        g.push(bsop2(0x0B, dst, 126, 128)); // s_cselect_b64 s[dst], exec, 0
        if sel == 1 {
            g.push(bsop2(0x11, 26, 24, 28)); // s_or_b64 P, A, B
        } else if sel >= 2 {
            g.push(bsop2(0x11, 26, 26, dst)); // s_or_b64 P, P, x
        }
    }
    // Insts 1..12 above are compares, four cselects and the ORs into P
    // (the fourth cselect's OR and one further OR make inst 12).
    g.push(bsop2(0x11, 26, 26, 24));
    g.extend(bvop3(0x101, 16, [128, 274, 26])); // 13: v_cndmask v16, 0, v18, P
    g.push(vop1(2, 17, 272)); // 14: v_readfirstlane s17, v16
    g.push(bsop2(0x0E, 8, 4, 129)); // 15: s_and_b32 s8, s4, 1
    g.push(sopc(S_CMP_EQ_U32, 8, 1)); // 16: s_cmp_eq_u32 s8, s1 (the gate)
    g.push(sop1(4, 20, 126)); // 17: s_mov_b64 s[20:21], exec (Esave)
    g.push(bsop2(0x0B, 22, 126, 128)); // 18: s_cselect_b64 Q, exec, 0
    // 19-20: the count halves select between the `P`-chain values (`s17`
    // and `v16`, both the count source when `P` is the full mask) and
    // carry them into S's M0 pack, so the P chain is observed by the
    // counts readback rather than dead.
    g.extend(bvop3(0x101, 19, [17, 272, 22])); // 19: v_cndmask v19, s17, v16, Q
    g.extend(bvop3(0x101, 20, [17, 272, 22])); // 20: v_cndmask v20, s17, v16, Q
    g.push(bsop2(0x13, 24, 22, 193)); // 21: s_xor_b64 R, Q, -1
    g.push(vop1(2, 9, 275)); // 22: v_readfirstlane s9, v19
    g.push(vop1(2, 10, 276)); // 23: v_readfirstlane s10, v20
    if o.elected <= 64 {
        g.push(vopc(0xD2, 128 + o.elected, 0)); // 24: v_cmpx_eq_u32 c, v0
    } else {
        g.push(vopc(0xD2, 255, 0));
        g.push(o.elected);
    }
    branch(
        &mut blocks,
        &mut patches,
        &mut g,
        S_CBRANCH_EXECZ,
        if o.b_via_k { 7 } else { 6 },
    );
    blocks.push(g);

    // S: pack the counts, VCC = EXEC & ~Q, send, branch on VCC.
    let mut s: Vec<u32> = Vec::new();
    s.extend([bsop2(0x0E, 124, 9, 255), 0x3FF]); // s_and_b32 m0, s9, 0x3FF
    s.push(bsop2(0x10, 124, 124, 11)); // s_or_b32 m0, m0, s11
    s.push(bsop2(0x15, 106, 126, 22)); // s_andn2_b64 vcc, exec, Q
    if o.barrier_in_s {
        s.push(S_BARRIER);
    }
    s.push(sendmsg(9));
    if o.exec_write_s {
        s.push(sop1(4, 126, 20)); // an EXEC write in S
    }
    if o.prim_in_s {
        s.extend(exp_inst(20, 0x1, [14, 0, 0, 0], false));
    }
    let s_base = if o.s_branch_execz {
        S_CBRANCH_EXECZ
    } else {
        S_CBRANCH_VCCNZ
    };
    branch(
        &mut blocks,
        &mut patches,
        &mut s,
        s_base,
        if o.b_via_k { 7 } else { 6 },
    );
    blocks.push(s);

    // B: the arm barrier, a channel-less pos0, the arm primitive, to J.
    let mut b: Vec<u32> = Vec::new();
    for _ in 0..o.b_barrier_count {
        b.push(S_BARRIER);
    }
    if o.exec_write_b && !o.exec_write_b_after_prim {
        b.push(sop1(4, 126, 20)); // an EXEC write in B, before the arm exports
    }
    b.extend(exp_inst(12, o.arm_pos_en, [19, 19, 19, 19], false));
    if !o.prim_in_s {
        b.extend(exp_inst(20, 0x1, [14, 0, 0, 0], false));
    }
    if o.exec_write_b_after_prim {
        b.push(sop1(4, 126, 20)); // an EXEC write in B, after the arm prim
    }
    if o.loop_b {
        // B branches back to itself (the loop body is B alone), falling
        // through to J when its compare is false.
        b.push(sopc(S_CMP_EQ_U32, 2, 2));
        branch(&mut blocks, &mut patches, &mut b, S_CBRANCH_SCC0, 5);
    } else {
        branch(&mut blocks, &mut patches, &mut b, S_BRANCH, 6);
    }
    blocks.push(b);

    // Optional K between B and J (an extra hop the shape refuses).
    if o.b_via_k {
        let mut k = vec![vop1(1, 15, 133)];
        branch(&mut blocks, &mut patches, &mut k, S_BRANCH, 7);
        blocks.push(k);
    }

    // J: restore EXEC (Esave), the program's own barrier, then exports.
    let j_pos = blocks.len();
    let mut j: Vec<u32> = vec![sop1(4, 126, 20)]; // s_mov_b64 exec, s[20:21]
    if o.j_barrier {
        j.push(S_BARRIER);
    }
    if o.lds_in_j {
        j.extend([0xD8D8_0000, 0x0200_0001]); // ds_read_b32 v2, v1
    }
    if o.sload_in_j {
        j.push(0xF400_0042); // s_load_dword s1, s[4:5], s0
    }
    if o.bufload_in_j {
        j.extend([0xDC30_8000, 0x0100_0000]); // global_load_dword v1, v0, s[0:1]
    }
    j.extend([
        vop1(1, 1, 256), // v_mov_b32 v1, v0 (thread index)
        vop1(6, 2, 257), // v_cvt_f32_u32 v2, v1
        vop1(1, 3, 244), // v_mov_b32 v3, 2.0
        vop1(1, 4, 128), // v_mov_b32 v4, 0
        vop1(1, 8, 242), // v_mov_b32 v8, 1.0
    ]);
    j.extend(exp_inst(12, 0xF, [2, 3, 4, 8], false));
    j.extend(exp_inst(32, 0xF, [2, 3, 4, 8], false));
    j.push(S_ENDPGM);
    blocks.push(j);
    let _ = j_pos;

    // Fix every branch target by block position.
    let mut starts: Vec<usize> = Vec::new();
    let mut at = 0;
    for b in &blocks {
        starts.push(at);
        at += b.len();
    }
    for (b, wi, base, target) in patches {
        let gi = (starts[b] + wi) as i32;
        let off = starts[target] as i32 - (gi + 1);
        blocks[b][wi] = base | u32::from(off as u16);
    }
    blocks.into_iter().flatten().collect()
}

fn emit_bform(words: &[u32], tag: &str) -> SpirvModule {
    let program = build(words, true);
    let (root, bindings) = wave_root();
    let module = emit_mesh_root(
        &program,
        &io_of_wave(&program),
        &root,
        &bindings,
        group_shape(128, 128, 128),
        MeshOptions::default(),
    )
    .expect("bform emit");
    dump_module(tag, &module.words);
    module
}

fn refuse_bform(words: &[u32], shape: MeshShape) -> &'static str {
    let program = build(words, true);
    let (root, bindings) = wave_root();
    match emit_mesh_root(
        &program,
        &io_of_wave(&program),
        &root,
        &bindings,
        shape,
        MeshOptions::default(),
    ) {
        Err(ShaderError::Unsupported { what, .. }) => what,
        other => panic!("expected a refusal, got {:?}", other.map(|m| m.words.len())),
    }
}

/// The J barrier and the synthetic join barrier both execute, the arm
/// barrier in B does not: exactly two `OpControlBarrier`s, the first
/// before the one `OpSetMeshOutputsEXT` (the invariant of section 3).
fn two_barriers_then_set_outputs(words: &[u32]) {
    let (mut barriers, mut sets) = (Vec::new(), Vec::new());
    let mut at = 5;
    while at < words.len() {
        let (op, count) = (words[at] & 0xFFFF, (words[at] >> 16) as usize);
        match op {
            224 => barriers.push(at),
            5295 => sets.push(at),
            _ => {}
        }
        at += count;
    }
    assert_eq!(barriers.len(), 2, "join barrier plus J's own, arm dropped");
    assert_eq!(sets.len(), 1, "one OpSetMeshOutputsEXT");
    assert!(barriers[0] < sets[0], "the join barrier comes first");
}

fn check_bform_run(
    module: &SpirvModule,
    elected: u32,
    gate_elected: bool,
    cull_word: bool,
    v: u32,
    p: u32,
    layout: SubgroupLayout,
    what: &str,
) {
    let gate_wave = if gate_elected {
        elected / 64
    } else {
        1 - elected / 64
    };
    let out = eval_mesh_group_subgroups(
        &module.words,
        &[m0(v, p), gate_wave],
        128,
        &[],
        POISON,
        layout,
    );
    let vv = v.min(128);
    let pp = if vv == 0 { 0 } else { p.min(128) };
    assert_eq!(counts(&out), (vv, pp), "{what}: counts");
    let mut pos = vec![POISON; 128 * 4];
    for n in 0..vv.min(128) as usize {
        pos[n * 4..n * 4 + 4].copy_from_slice(&[f(n as f32), f(2.0), f(0.0), f(1.0)]);
    }
    assert_eq!(positions(&out), pos, "{what}: positions");
    assert_eq!(out[&(30, 0)], pos, "{what}: param0");
    let mut idx = vec![POISON; 128 * 3];
    for slot in 0..pp as usize {
        let tri = if slot as u32 == elected && gate_elected && !cull_word && elected + 2 < vv {
            [elected, elected + 1, elected + 2]
        } else {
            [0; 3]
        };
        idx[slot * 3..slot * 3 + 3].copy_from_slice(&tri);
    }
    assert_eq!(indices(&out), idx, "{what}: indices");
}

#[test]
fn a_bform_arm_barrier_replays_only_under_the_gate_for_each_elected_thread() {
    for elected in [0u32, 63, 64, 70, 127] {
        for gate_elected in [true, false] {
            let mut o = bform_default();
            o.elected = elected;
            let words = bform_words(&o);
            let module = emit_bform(
                &words,
                &format!("mesh_bform_gate_{elected}_{}", u8::from(gate_elected)),
            );
            assert_eq!(module.required_subgroup_size, Some(64), "c {elected}");
            two_barriers_then_set_outputs(&module.words);
            // The G reproduction carries the full inst 0..25 chain.
            let program = build(&words, true);
            let g = &program.blocks[3].insts;
            assert_eq!(g[0].name(), "s_mov_b64", "G inst 0 restores the saved pair");
            assert_eq!(g[17].name(), "s_mov_b64", "G inst 17 saves EXEC");
            assert_eq!(
                g[18].name(),
                "s_cselect_b64",
                "G inst 18 takes the gate pair"
            );
            assert_eq!(g[21].name(), "s_xor_b64", "G inst 21 inverts Q");
            assert_eq!(g[24].name(), "v_cmpx_eq_u32", "G inst 24 elects the thread");
            // The saved pair P at G@0 is a real phi of the two prefix
            // arms' distinct saves (round-1 review: this must never
            // silently collapse to a single definition again).
            for reg in [20u8, 21] {
                let phi = program.blocks[3]
                    .phis
                    .iter()
                    .find(|p| p.reg == Reg::S(reg))
                    .unwrap_or_else(|| panic!("G has a phi for s[{reg}]"));
                assert_eq!(phi.args.len(), 2, "s[{reg}] phi has one arg per prefix arm");
                assert_ne!(
                    phi.args[0], phi.args[1],
                    "s[{reg}] phi args are distinct saves"
                );
                assert_eq!(
                    g[0].read(Reg::S(reg)),
                    Some(phi.value),
                    "G@0 reads the s[{reg}] phi"
                );
            }
            for (v, p) in [(128u32, 128u32), (70, 60), (3, 2), (0, 5), (5000, 5000)] {
                check_bform_run(
                    &module,
                    elected,
                    gate_elected,
                    false,
                    v,
                    p,
                    ascending(64),
                    &format!("c {elected} gate {gate_elected} V {v} P {p}"),
                );
            }
        }
    }
    // The subgroups in reverse order give the same slots.
    let mut o = bform_default();
    o.elected = 70;
    let module = emit_bform(&bform_words(&o), "mesh_bform_reversed_70");
    check_bform_run(
        &module,
        70,
        true,
        false,
        128,
        128,
        SubgroupLayout {
            width: 64,
            reversed: true,
        },
        "c 70 reversed subgroups",
    );
}

#[test]
fn bform_thread_index_forms_and_a_culled_arm_word() {
    for form in [0u32, 1, 2, 3] {
        let mut o = bform_default();
        o.form = form;
        o.elected = 70;
        let words = bform_words(&o);
        let program = build(&words, true);
        let names: Vec<&str> = program
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter().map(|i| i.name()))
            .collect();
        let want = if form == 2 {
            "v_add_lshl_u32"
        } else {
            "v_lshl_add_u32"
        };
        assert!(names.contains(&want), "form {form} uses {want}");
        let module = emit_bform(&words, &format!("mesh_bform_form_{form}_70"));
        for (v, p) in [(128u32, 128u32), (70, 60), (0, 5)] {
            check_bform_run(
                &module,
                70,
                true,
                false,
                v,
                p,
                ascending(64),
                &format!("form {form} V {v} P {p}"),
            );
        }
    }
    // A culled arm word (bit 31) replays as a culled slot, never drawn.
    let mut o = bform_default();
    o.cull_word = true;
    let module = emit_bform(&bform_words(&o), "mesh_bform_culled_70");
    check_bform_run(
        &module,
        70,
        true,
        true,
        128,
        128,
        ascending(64),
        "culled arm word",
    );
    // Gate true with c at or past P': no replay, counts still set.
    let mut o = bform_default();
    o.elected = 127;
    let module = emit_bform(&bform_words(&o), "mesh_bform_gate_past_p_127");
    check_bform_run(
        &module,
        127,
        true,
        false,
        128,
        60,
        ascending(64),
        "gate true, c >= P'",
    );
}

#[test]
fn bform_cfg_plan_pins_j_as_the_exit_every_invocation_reaches() {
    let words = bform_words(&bform_default());
    let program = build(&words, true);
    // Layout positions: G = 3, S = 4, B = 5, J = 6.
    let (g_block, s_block, b_block, j_block) = (3usize, 4usize, 5usize, 6usize);
    assert!(
        program.blocks[s_block]
            .insts
            .iter()
            .any(|i| i.name() == "s_sendmsg")
    );
    assert!(
        program.blocks[b_block]
            .insts
            .iter()
            .any(|i| i.name() == "s_barrier")
    );
    assert!(
        program.blocks[j_block]
            .insts
            .iter()
            .any(|i| i.name() == "s_barrier")
    );
    let plan = crate::cfg::plan(&program).expect("structured");
    // The pinned plan (design section 3.5, observed from `cfg::plan` and
    // not forced): the prefix branch's merge is G; G itself is a ladder
    // entry (its plain selection is cleared) with steps S and B exiting
    // to J. No synthetic merge, no loop.
    assert_eq!(plan.selection[0], Some(g_block), "the prefix merge is G");
    assert_eq!(plan.selection[g_block], None, "G is a ladder entry");
    assert_eq!(plan.ladders.len(), 1, "one ladder: {:?}", plan.ladders);
    let ladder = &plan.ladders[0];
    assert_eq!(ladder.entry, g_block, "the ladder enters at G");
    assert!(
        matches!(ladder.steps[0], crate::cfg::LadderStep::Block(b) if b == s_block),
        "first ladder step is S: {:?}",
        ladder.steps
    );
    assert!(
        matches!(ladder.steps[1], crate::cfg::LadderStep::Block(b) if b == b_block),
        "second ladder step is B: {:?}",
        ladder.steps
    );
    assert_eq!(ladder.steps.len(), 2, "steps are exactly S and B");
    assert!(
        matches!(ladder.exits[..], [crate::cfg::Target::Block(j)] if j == j_block),
        "the ladder exits only to J: {:?}",
        ladder.exits
    );
    assert!(
        plan.merges.is_empty(),
        "no synthetic merge: {:?}",
        plan.merges
    );
    assert!(plan.loops.is_empty(), "no loop: {:?}", plan.loops);
    // The property the join needs (design section 3.5): no path from the
    // entry to an end avoids J, so every invocation reaches the join
    // barrier and OpSetMeshOutputsEXT in uniform control flow.
    let mut seen = vec![false; program.blocks.len()];
    let mut stack = vec![0usize];
    seen[0] = true;
    while let Some(b) = stack.pop() {
        if b == j_block {
            continue;
        }
        let succs: Vec<usize> = program.blocks[b].exit.successors().to_vec();
        assert!(
            !succs.is_empty(),
            "a path from entry reaches an end avoiding J"
        );
        for t in succs {
            if !seen[t] {
                seen[t] = true;
                stack.push(t);
            }
        }
    }
    assert!(
        plan.nodes.contains(&crate::cfg::Node::Block(j_block)),
        "J is a node of the plan"
    );
    let module = emit_bform(&words, "mesh_bform_cfg_70");
    two_barriers_then_set_outputs(&module.words);
    let _ = (g_block, s_block, b_block);
}

#[test]
fn bform_refusals_are_named() {
    let shape = group_shape(128, 128, 128);
    let refused = |o: &BFormOpts| refuse_bform(&bform_words(o), shape);
    let mut o = bform_default();

    o.barrier_in_s = true;
    assert_eq!(refused(&o), "mesh barrier placement", "barrier in S");
    o = bform_default();
    o.b_barrier_count = 2;
    assert_eq!(refused(&o), "mesh barrier placement", "two arm barriers");
    o = bform_default();
    o.j_barrier = false;
    assert_eq!(refused(&o), "mesh barrier placement", "no barrier in J");
    o = bform_default();
    o.lds_in_j = true;
    let mut lds_shape = shape;
    lds_shape.lds_bytes = 16;
    assert_eq!(
        refuse_bform(&bform_words(&o), lds_shape),
        "mesh barrier placement",
        "LDS reachable from G"
    );
    o = bform_default();
    o.loop_b = true;
    assert_eq!(
        refused(&o),
        "mesh barrier placement",
        "arm barrier in a loop"
    );

    o = bform_default();
    o.exec_write_s = true;
    assert_eq!(
        refused(&o),
        "mesh alloc request placement",
        "EXEC write in S"
    );
    o = bform_default();
    o.exec_write_b = true;
    assert_eq!(
        refused(&o),
        "mesh arm export",
        "arm prim under a restored EXEC in B (!= branch EXEC)"
    );
    o = bform_default();
    o.exec_write_b_after_prim = true;
    assert_eq!(
        refused(&o),
        "mesh alloc request placement",
        "EXEC write in B after the arm prim"
    );
    o = bform_default();
    o.sload_in_j = true;
    assert_eq!(
        refused(&o),
        "mesh barrier placement",
        "scalar load reachable from G"
    );
    o = bform_default();
    o.bufload_in_j = true;
    assert_eq!(
        refused(&o),
        "mesh barrier placement",
        "global load reachable from G"
    );
    o = bform_default();
    o.end_before_j = true;
    assert_eq!(
        refused(&o),
        "mesh alloc request placement",
        "Exit::End before J (join not on every path)"
    );
    o = bform_default();
    o.s_branch_execz = true;
    assert_eq!(
        refused(&o),
        "mesh alloc request placement",
        "S exit not wave-uniform"
    );
    o = bform_default();
    o.b_via_k = true;
    assert_eq!(
        refused(&o),
        "mesh alloc request placement",
        "B does not jump to J (J preds wrong)"
    );

    o = bform_default();
    o.prim_in_s = true;
    assert_eq!(
        refused(&o),
        "mesh arm export",
        "prim in S of the branching shape"
    );
    o = bform_default();
    o.arm_pos_en = 0xF;
    assert_eq!(refused(&o), "mesh arm export", "channelled pos0 in B");

    o = bform_default();
    o.form = 4;
    assert_eq!(
        refused(&o),
        "mesh alloc request placement",
        "masked field is not the extracted index"
    );
}

// ---- #403: exec_is_full across s_mov_b64 SGPR saves, inline -1 and wave32 s_mov_b32 ----

fn bform_mov_save_words(
    elected: u32,
    init_exec_src: Option<u32>,
    arm_save_mov64: bool,
    spoof_high_half: bool,
) -> Vec<u32> {
    let mut blocks: Vec<Vec<u32>> = Vec::new();
    let mut patches: Vec<(usize, usize, u32, usize)> = Vec::new();
    let branch = |blocks: &mut Vec<Vec<u32>>,
                  patches: &mut Vec<(usize, usize, u32, usize)>,
                  w: &mut Vec<u32>,
                  base: u32,
                  target: usize| {
        patches.push((blocks.len(), w.len(), base, target));
        w.push(base);
    };

    let mut a0 = Vec::new();
    if let Some(src) = init_exec_src {
        if src == u32::MAX {
            a0.extend([sop1(4, 126, 255), u32::MAX]); // s_mov_b64 exec, literal(u32::MAX)
        } else {
            a0.push(sop1(4, 126, src)); // s_mov_b64 exec, <src>
        }
    }
    a0.extend(mbcnt_lo(1, ALL_ONES));
    a0.extend([0xD766_0001, (257 << 9) | 193]); // v_mbcnt_hi v1, -1, v1
    a0.push(sop2_bfe(4, 3));
    a0.push(0x0004_0018); // s_bfe_u32 s4, s3, bits 27:24
    a0.extend(bvop3(0x346, 0, [4, 134, 257])); // v_lshl_add v0, s4, 6, v1
    a0.extend([
        vop2(37, 9, 129, 0),
        vop2(26, 10, 138, 9),
        vop2(37, 11, 130, 0),
        vop2(26, 12, 148, 11),
        vop2(28, 13, 256, 10),
        vop2(28, 14, 269, 12),
    ]);
    a0.extend([bsop2(0x0E, 11, 2, 255), 0xFFFF_F000]);
    a0.push(vop1(1, 18, 2));
    a0.push(sopc(S_CMP_EQ_U32, 4, 1));
    branch(&mut blocks, &mut patches, &mut a0, S_CBRANCH_SCC1, 2);
    blocks.push(a0);

    let save_op = if arm_save_mov64 { 4 } else { 0x24 };
    let mut a2 = vec![sop1(save_op, 20, 126)];
    branch(&mut blocks, &mut patches, &mut a2, S_BRANCH, 3);
    blocks.push(a2);
    let mut a1 = vec![sop1(save_op, 20, 126)];
    branch(&mut blocks, &mut patches, &mut a1, S_BRANCH, 3);
    blocks.push(a1);

    let restore_src = if spoof_high_half { 21 } else { 20 };
    let mut g: Vec<u32> = vec![sop1(4, 126, restore_src)]; // G@0: s_mov_b64 exec, s[restore:...]
    for sel in 0..4 {
        g.push(sopc(S_CMP_EQ_U32, 4, 4));
        let dst = [24, 28, 30, 12][sel];
        g.push(bsop2(0x0B, dst, 126, 128));
        if sel == 1 {
            g.push(bsop2(0x11, 26, 24, 28));
        } else if sel >= 2 {
            g.push(bsop2(0x11, 26, 26, dst));
        }
    }
    g.push(bsop2(0x11, 26, 26, 24));
    g.extend(bvop3(0x101, 16, [128, 274, 26]));
    g.push(vop1(2, 17, 272));
    g.push(bsop2(0x0E, 8, 4, 129));
    g.push(sopc(S_CMP_EQ_U32, 8, 1));
    g.push(sop1(4, 20, 126));
    g.push(bsop2(0x0B, 22, 126, 128));
    g.extend(bvop3(0x101, 19, [17, 272, 22]));
    g.extend(bvop3(0x101, 20, [17, 272, 22]));
    g.push(bsop2(0x13, 24, 22, 193));
    g.push(vop1(2, 9, 275));
    g.push(vop1(2, 10, 276));
    if elected <= 64 {
        g.push(vopc(0xD2, 128 + elected, 0));
    } else {
        g.push(vopc(0xD2, 255, 0));
        g.push(elected);
    }
    branch(&mut blocks, &mut patches, &mut g, S_CBRANCH_EXECZ, 6);
    blocks.push(g);

    let mut s = vec![
        bsop2(0x0E, 124, 9, 255),
        0x3FF,
        bsop2(0x10, 124, 124, 11),
        bsop2(0x15, 106, 126, 22),
        sendmsg(9),
    ];
    branch(&mut blocks, &mut patches, &mut s, S_CBRANCH_VCCNZ, 6);
    blocks.push(s);

    let mut b = vec![S_BARRIER];
    b.extend(exp_inst(12, 0, [19, 19, 19, 19], false));
    b.extend(exp_inst(20, 0x1, [14, 0, 0, 0], false));
    branch(&mut blocks, &mut patches, &mut b, S_BRANCH, 6);
    blocks.push(b);

    let mut j = vec![
        sop1(4, 126, 20),
        S_BARRIER,
        vop1(1, 1, 256),
        vop1(6, 2, 257),
        vop1(1, 3, 244),
        vop1(1, 4, 128),
        vop1(1, 8, 242),
    ];
    j.extend(exp_inst(12, 0xF, [2, 3, 4, 8], false));
    j.extend(exp_inst(32, 0xF, [2, 3, 4, 8], false));
    j.push(S_ENDPGM);
    blocks.push(j);

    let mut starts = Vec::new();
    let mut at = 0;
    for blk in &blocks {
        starts.push(at);
        at += blk.len();
    }
    for (blk, wi, base, target) in patches {
        let gi = (starts[blk] + wi) as i32;
        let off = starts[target] as i32 - (gi + 1);
        blocks[blk][wi] = base | u32::from(off as u16);
    }
    blocks.into_iter().flatten().collect()
}

#[test]
fn bform_exec_init_neg1_and_s_mov_b64_save_restore_phi_matches_model() {
    let words = bform_mov_save_words(70, Some(193), true, false);
    let program = build(&words, true);
    let g = &program.blocks[3].insts;
    assert_eq!(g[0].name(), "s_mov_b64");
    for reg in [20u8, 21] {
        let phi = program.blocks[3]
            .phis
            .iter()
            .find(|p| p.reg == Reg::S(reg))
            .unwrap_or_else(|| panic!("G has a phi for s[{reg}]"));
        assert_eq!(phi.args.len(), 2);
        assert_ne!(phi.args[0], phi.args[1]);
        assert_eq!(g[0].read(Reg::S(reg)), Some(phi.value));
    }
    let module = emit_bform(&words, "mesh_bform_mov64_neg1_70");
    assert_eq!(module.required_subgroup_size, Some(64));
    assert!(
        assert_function_controls("mesh_bform_mov64_neg1_70", &module.words).1 >= 4,
        "mesh helpers must carry DontInline"
    );
    two_barriers_then_set_outputs(&module.words);
    for gate_elected in [true, false] {
        for (v, p) in [(128u32, 128u32), (70, 60), (0, 5)] {
            check_bform_run(
                &module,
                70,
                gate_elected,
                false,
                v,
                p,
                ascending(64),
                &format!("mov64 neg1 gate {gate_elected} V {v} P {p}"),
            );
        }
    }
}

#[test]
fn exec_is_full_refuses_non_full_constants_and_high_half_spoofs() {
    let shape = group_shape(128, 128, 128);
    // Inline 0, 1, 2 and 32-bit literal u32::MAX (zero-extended in s_mov_b64).
    for (src, label) in [
        (128u32, "inline 0"),
        (129, "inline 1"),
        (130, "inline 2"),
        (u32::MAX, "32-bit literal u32::MAX"),
    ] {
        let words = bform_mov_save_words(70, Some(src), true, false);
        assert_eq!(
            refuse_bform(&words, shape),
            "mesh alloc request placement",
            "{label}"
        );
    }
    // Restoring from the high half s[21] of the saved pair s[20:21] must not spoof.
    let spoof = bform_mov_save_words(70, Some(193), true, true);
    assert_eq!(
        refuse_bform(&spoof, shape),
        "mesh alloc request placement",
        "pair high half cannot spoof full mask"
    );
}

#[derive(Clone, Copy)]
enum Mov32Case {
    InlineNeg1Chain,
    LiteralAllOnesChain,
    ConstZero,
    ConstOne,
    HighHalfSpoof,
    ExecLoNeg1,
    ExecHiZero,
}

fn late_mov32_words(wave64: bool, elected: u32, case: Mov32Case) -> Vec<u32> {
    let mut blocks: Vec<Vec<u32>> = Vec::new();
    let mut patches: Vec<(usize, usize, u32, usize)> = Vec::new();
    let branch = |blocks: &mut Vec<Vec<u32>>,
                  patches: &mut Vec<(usize, usize, u32, usize)>,
                  w: &mut Vec<u32>,
                  base: u32,
                  target: usize| {
        patches.push((blocks.len(), w.len(), base, target));
        w.push(base);
    };
    let shift_const = if wave64 { 134 } else { 133 }; // 6 for wave64, 5 for wave32

    // Entry (block 0): compute thread index v0, initialize s20, branch on wave == 0.
    let mut a0 = Vec::new();
    a0.extend(mbcnt_lo(1, ALL_ONES));
    if wave64 {
        a0.extend([0xD766_0001, (257 << 9) | 193]); // v_mbcnt_hi v1, -1, v1
    }
    a0.push(sop2_bfe(4, 3));
    a0.push(0x0004_0018); // s_bfe_u32 s4, s3, bits 27:24
    a0.extend(bvop3(0x346, 0, [4, shift_const, 257])); // v_lshl_add v0, s4, log2(W), v1
    match case {
        Mov32Case::InlineNeg1Chain => a0.push(sop1(3, 20, 193)), // s_mov_b32 s20, -1
        Mov32Case::LiteralAllOnesChain => {
            a0.extend([sop1(3, 20, 255), u32::MAX]); // s_mov_b32 s20, 0xFFFFFFFF
        }
        Mov32Case::ConstZero => a0.push(sop1(3, 20, 128)), // s_mov_b32 s20, 0
        Mov32Case::ConstOne => a0.push(sop1(3, 20, 129)),  // s_mov_b32 s20, 1
        Mov32Case::HighHalfSpoof => {
            a0.push(sop1(4, 20, 126)); // s_mov_b64 s[20:21], exec
        }
        Mov32Case::ExecLoNeg1 => a0.push(sop1(3, 126, 193)), // s_mov_b32 exec_lo, -1
        Mov32Case::ExecHiZero => a0.push(sop1(3, 127, 128)), // s_mov_b32 exec_hi, 0 (Trap 1!)
    }
    a0.push(sopc(S_CMP_EQ_U32, 4, 128));
    branch(&mut blocks, &mut patches, &mut a0, S_CBRANCH_SCC1, 2);
    blocks.push(a0);

    // Block 1 (arm 2) & Block 2 (arm 1): copy into s22 (or copy s21 for spoof) -> Phi at G.
    let mut a2 = match case {
        Mov32Case::HighHalfSpoof => vec![sop1(3, 22, 21)], // s_mov_b32 s22, s21 (high half)
        Mov32Case::ExecLoNeg1 | Mov32Case::ExecHiZero => vec![sop1(3, 22, 193)],
        _ => vec![sop1(3, 22, 20)], // s_mov_b32 s22, s20
    };
    branch(&mut blocks, &mut patches, &mut a2, S_BRANCH, 3);
    blocks.push(a2);

    let mut a1 = match case {
        Mov32Case::InlineNeg1Chain => vec![sop1(3, 22, 255), u32::MAX],
        Mov32Case::LiteralAllOnesChain => vec![sop1(3, 22, 193)],
        Mov32Case::HighHalfSpoof => vec![sop1(3, 22, 21)],
        Mov32Case::ExecLoNeg1 | Mov32Case::ExecHiZero => vec![sop1(3, 22, 193)],
        _ => vec![sop1(3, 22, 20)],
    };
    branch(&mut blocks, &mut patches, &mut a1, S_BRANCH, 3);
    blocks.push(a1);

    // Block 3 (G): consume the saved mask, then elect thread `elected`.
    let mut g = Vec::new();
    match case {
        Mov32Case::ExecLoNeg1 | Mov32Case::ExecHiZero => {
            // EXEC was written directly by s_mov_b32 exec_{lo,hi}.
        }
        _ if wave64 => {
            g.push(sop1(3, 23, 193)); // s_mov_b32 s23, -1
            g.push(sop1(4, 126, 22)); // s_mov_b64 exec, s[22:23]
        }
        _ => {
            g.push(sop1(0x3c, 24, 22)); // s_and_saveexec_b32 s24, s22
        }
    }
    if elected <= 64 {
        g.push(vopc(0xD2, 128 + elected, 0));
    } else {
        g.push(vopc(0xD2, 255, 0));
        g.push(elected);
    }
    branch(&mut blocks, &mut patches, &mut g, S_CBRANCH_EXECZ, 5);
    blocks.push(g);

    // Block 4 (S): send alloc request, fall through to J.
    let mut s = vec![sop1(3, M0, 2), sendmsg(9)];
    branch(&mut blocks, &mut patches, &mut s, S_BRANCH, 5);
    blocks.push(s);

    // Block 5 (J): restore EXEC if saved, then export pos0 and param0.
    let mut j = Vec::new();
    if !matches!(case, Mov32Case::ExecLoNeg1 | Mov32Case::ExecHiZero) && !wave64 {
        j.push(sop1(4, 126, 24));
    }
    j.extend([
        vop1(1, 1, 256),
        vop1(6, 2, 257),
        vop1(1, 3, 244),
        vop1(1, 4, 128),
        vop1(1, 8, 242),
    ]);
    j.extend(exp_inst(12, 0xF, [2, 3, 4, 8], false));
    j.extend(exp_inst(32, 0xF, [2, 3, 4, 8], false));
    j.push(S_ENDPGM);
    blocks.push(j);

    let mut starts = Vec::new();
    let mut at = 0;
    for blk in &blocks {
        starts.push(at);
        at += blk.len();
    }
    for (blk, wi, base, target) in patches {
        let gi = (starts[blk] + wi) as i32;
        let off = starts[target] as i32 - (gi + 1);
        blocks[blk][wi] = base | u32::from(off as u16);
    }
    blocks.into_iter().flatten().collect()
}

#[test]
fn the_late_join_finds_dominators_as_a_tree() {
    use crate::spirv::work_count::{self, Work};
    let program = build(
        &late_mov32_words(false, 0, Mov32Case::InlineNeg1Chain),
        false,
    );
    let (root, bindings) = wave_root();
    work_count::take(Work::DominatorSteps);
    emit_mesh_root(
        &program,
        &io_of_wave(&program),
        &root,
        &bindings,
        group_shape(64, 64, 64),
        MeshOptions::default(),
    )
    .expect("emit");
    // Only the tree counts, and no other analysis of a mesh program asks for dominators.
    let steps = work_count::take(Work::DominatorSteps);
    let blocks = program.blocks.len() as u64;
    assert!(
        steps > 0 && steps <= 16 * blocks,
        "{steps} steps for {blocks} blocks"
    );
}

#[test]
fn wave32_s_mov_b32_neg1_and_save_restore_chain_matches_model() {
    let shape32 = group_shape(64, 64, 64);
    for (case, tag) in [
        (Mov32Case::InlineNeg1Chain, "inline_neg1"),
        (Mov32Case::LiteralAllOnesChain, "literal_all_ones"),
    ] {
        for elected in [0u32, 35] {
            let words = late_mov32_words(false, elected, case);
            let program = build(&words, false);
            let (root, bindings) = wave_root();
            let module = emit_mesh_root(
                &program,
                &io_of_wave(&program),
                &root,
                &bindings,
                shape32,
                MeshOptions::default(),
            )
            .expect("wave32 s_mov_b32 late emit");
            dump_module(&format!("mesh_late_mov32_{tag}_{elected}"), &module.words);
            assert_eq!(module.required_subgroup_size, Some(32));
            for (v, p) in [(64u32, 64u32), (35, 20), (0, 5)] {
                let out = eval_mesh_group_subgroups(
                    &module.words,
                    &[m0(v, p), 0],
                    64,
                    &[],
                    POISON,
                    ascending(32),
                );
                let vv = v.min(64);
                let pp = if vv == 0 { 0 } else { p.min(64) };
                assert_eq!(counts(&out), (vv, pp), "{tag} c {elected} V {v} P {p}");
                let mut pos = vec![POISON; 64 * 4];
                for n in 0..vv as usize {
                    pos[n * 4..n * 4 + 4].copy_from_slice(&[f(n as f32), f(2.0), f(0.0), f(1.0)]);
                }
                assert_eq!(positions(&out), pos, "{tag} c {elected} V {v} P {p}");
                assert_eq!(out[&(30, 0)], pos, "{tag} c {elected} V {v} P {p}");
            }
        }
    }

    // Wave32 refusals: 0, 1, and high-half spoof.
    for (case, label) in [
        (Mov32Case::ConstZero, "wave32 s_mov_b32 0"),
        (Mov32Case::ConstOne, "wave32 s_mov_b32 1"),
        (Mov32Case::HighHalfSpoof, "wave32 high-half spoof"),
    ] {
        let words = late_mov32_words(false, 0, case);
        let program = build(&words, false);
        let (root, bindings) = wave_root();
        let err = emit_mesh_root(
            &program,
            &io_of_wave(&program),
            &root,
            &bindings,
            shape32,
            MeshOptions::default(),
        )
        .expect_err("refused");
        assert!(
            matches!(
                err,
                ShaderError::Unsupported {
                    what: "mesh alloc request placement",
                    ..
                }
            ),
            "{label}: got {err:?}"
        );
    }

    // Wave64 full-EXEC `ExecLoNeg1` (`s_mov_b32 exec_lo, -1` leaving entry
    // EXEC_HI all-active) emits and matches the 128-lane two-wave64 model (#528),
    // while `s_mov_b32 s23, -1` + `s_mov_b64 exec, s[22:23]` (split scalar chain),
    // `ExecHiZero` (`s_mov_b32 exec_hi, 0` Trap 1), `ConstZero`, and `ConstOne`
    // stay refused as "mesh alloc request placement".
    {
        let words = late_mov32_words(true, 70, Mov32Case::ExecLoNeg1);
        let program = build(&words, true);
        let (root, bindings) = wave_root();
        let module = emit_mesh_root(
            &program,
            &io_of_wave(&program),
            &root,
            &bindings,
            group_shape(128, 128, 128),
            MeshOptions::default(),
        )
        .expect("wave64 s_mov_b32 exec_lo, -1");
        assert_eq!(module.required_subgroup_size, Some(64));
        let out = eval_mesh_group_subgroups(
            &module.words,
            &[m0(64, 64), 0],
            128,
            &[],
            POISON,
            ascending(64),
        );
        assert_eq!(counts(&out), (64, 64), "wave64 s_mov_b32 exec_lo, -1");
    }
    for (case, label) in [
        (Mov32Case::InlineNeg1Chain, "wave64 s_mov_b32 -1 SGPR chain"),
        (
            Mov32Case::ExecHiZero,
            "wave64 s_mov_b32 exec_hi, 0 (Trap 1)",
        ),
        (Mov32Case::ConstZero, "wave64 s_mov_b32 0"),
        (Mov32Case::ConstOne, "wave64 s_mov_b32 1"),
    ] {
        let words = late_mov32_words(true, 70, case);
        assert_eq!(
            refuse_bform(&words, group_shape(128, 128, 128)),
            "mesh alloc request placement",
            "{label}"
        );
    }
}

#[test]
fn s1_one_away_mesh_and_pixel() {
    use super::half_export::widen;
    use super::half_interp::{p1ll, p2h};
    let (d0, d1) = (0x3C00_4000u32, 0x3555_BC00u32);

    // (1) 16-bit neighbor: param0 (EN=0xF, 8 halves) + param1 (compr EN=0xF, 4 halves).
    let words16 = split_mesh_words(&[
        exp_inst(32, 0xF, [20, 21, 22, 23], false),
        exp_inst(33, 0xF, [22, 23, 0, 0], true),
    ]);
    let packed16 = ParamWidths::pack_locations([(0, true, true), (1, true, false)]).expect("pack");
    let explicit16 = ParamWidths::with_half_rows([0, 1]).with_split_half_row_targets([(0, 2)]);
    let second = [widen(0x3C00), widen(0x0001), widen(0xFBFF), widen(0x4000)];
    let want_p1 = [widen(0x3C00), widen(0x0001), widen(0xFBFF), widen(0x4000)];

    for (tag, widths) in [("pack", &packed16), ("explicit", &explicit16)] {
        let module = emit_with(&words16, widths, &format!("mesh_s1_16bit_{tag}")).expect("emit");
        let out = run3(&module, m0(4, 0), d0, d1);
        for n in 0..4 {
            assert_eq!(
                row_lane(&out, u32::from(widths.primary_location(0)), n),
                half_row_of(d0, d1, n as u32)
            );
            assert_eq!(
                row_lane(&out, u32::from(widths.split_location(0).unwrap()), n),
                second
            );
            assert_eq!(
                row_lane(&out, u32::from(widths.primary_location(1)), n),
                want_p1
            );
        }
    }

    // (2) 32-bit neighbor: param0 (EN=0xF, 8 halves) + param1 (EN=0xF, 4 f32s) -> Loc 0, 1, 2.
    let words32 = split_mesh_words(&[
        exp_inst(32, 0xF, [20, 21, 22, 23], false),
        exp_inst(33, 0xF, [20, 21, 22, 23], false),
    ]);
    let packed32 = ParamWidths::pack_locations([(0, true, true), (1, false, false)]).expect("pack");
    let mod32 = emit_with(&words32, &packed32, "mesh_s1_32bit").expect("emit32");
    let out32 = run3(&mod32, m0(4, 0), d0, d1);
    for n in 0..4 {
        assert_eq!(row_lane(&out32, 0, n), half_row_of(d0, d1, n as u32));
        assert_eq!(row_lane(&out32, 1, n), second);
        assert_eq!(
            row_lane(&out32, 2, n),
            [
                d0.wrapping_add(n as u32),
                d1.wrapping_add(n as u32),
                0x0001_3C00,
                0x4000_FBFF,
            ]
        );
    }

    // Matching Fragment shader reading attr0.xyzw (f16) + attr1.xyzw (flat f32).
    let mut fw = Vec::new();
    for (chan, (d, t)) in [(3, 4), (5, 6), (7, 8), (9, 10)].into_iter().enumerate() {
        fw.extend(p1ll(d, 0, chan as u32, 0, 0));
        fw.extend(p2h(d, 0, chan as u32, 0, 1, d, false));
        fw.extend(p1ll(t, 0, chan as u32, 1, 0));
        fw.extend(p2h(d, 0, chan as u32, 1, 1, t, true));
    }
    for ch in 0..4u32 {
        fw.push(0xC800_0000 | ((11 + ch) << 18) | (2 << 16) | (1 << 10) | (ch << 8) | 2);
    }
    let exp_f = |t, en, v: [u32; 4], compr, done| {
        let mut e = exp_inst(t, en, v, compr);
        e[0] |= u32::from(done) << 11;
        e
    };
    fw.extend(exp_f(0, 0xF, [3, 5, 0, 0], true, false));
    fw.extend(exp_f(1, 0xF, [7, 9, 0, 0], true, false));
    fw.extend(exp_f(2, 0xF, [11, 12, 13, 14], false, true));
    fw.push(S_ENDPGM);
    let fprog = build(&fw, false);
    let finputs: Vec<(Value, Input)> = [(0u8, 0u8), (1, 1)]
        .into_iter()
        .filter_map(|(reg, idx)| {
            let (_, v) = fprog.inputs.iter().find(|(r, _)| *r == Reg::V(reg))?;
            Some((
                *v,
                Input::Barycentric {
                    kind: crate::io::Barycentric::PerspectiveCenter,
                    index: idx,
                },
            ))
        })
        .collect();
    let fio = Io {
        inputs: finputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let fmod = emit_fragment_root_with(
        &fprog,
        &fio,
        &RootBlock::layout(&[], false).expect("root"),
        &[],
        &packed32,
    )
    .expect("fs s1 mesh");
    dump_module("fs_mesh_s1_32bit", &fmod.words);
    let mut mem = std::collections::BTreeMap::new();
    let fout = eval_spirv_stage(
        &fmod.words,
        &[],
        &mut mem,
        &[
            (30, 0, row_lane(&out32, 0, 1)),
            (30, 1, row_lane(&out32, 1, 1)),
            (30, 2, row_lane(&out32, 2, 1)),
        ],
    );
    assert_eq!(fout[&(30, 0)][..], row_lane(&out32, 0, 1)[..]);
    assert_eq!(fout[&(30, 1)][..], row_lane(&out32, 1, 1)[..]);
    assert_eq!(fout[&(30, 2)][..], row_lane(&out32, 2, 1)[..]);
}

#[test]
fn s2_consecutive_split_mesh_and_pixel() {
    use super::half_export::widen;
    let (d0, d1) = (0x3C00_4000u32, 0x3555_BC00u32);
    let words = split_mesh_words(&[
        exp_inst(32, 0xF, [20, 21, 22, 23], false),
        exp_inst(33, 0xF, [22, 23, 20, 21], false),
    ]);
    let widths = ParamWidths::pack_locations([(0, true, true), (1, true, true)]).expect("pack s2");
    let module = emit_with(&words, &widths, "mesh_s2_consecutive").expect("emit");
    let out = run3(&module, m0(4, 0), d0, d1);
    let c_halves = [widen(0x3C00), widen(0x0001), widen(0xFBFF), widen(0x4000)];
    for n in 0..4 {
        let dyn_halves = half_row_of(d0, d1, n as u32);
        assert_eq!(row_lane(&out, 0, n), dyn_halves);
        assert_eq!(row_lane(&out, 1, n), c_halves);
        assert_eq!(row_lane(&out, 2, n), c_halves);
        assert_eq!(row_lane(&out, 3, n), dyn_halves);
    }
}

#[test]
fn s3_param31_split_mesh_and_pixel() {
    use super::half_export::widen;
    let (d0, d1) = (0x3C00_4000u32, 0x3555_BC00u32);
    let words = split_mesh_words(&[exp_inst(63, 0xF, [20, 21, 22, 23], false)]);
    let packed = ParamWidths::pack_locations([(31, true, true)]).expect("pack");
    let explicit = ParamWidths::with_half_rows([31]).with_split_half_row_targets([(31, 0)]);
    let c_halves = [widen(0x3C00), widen(0x0001), widen(0xFBFF), widen(0x4000)];

    for (tag, widths, l0, l1) in [("pack", &packed, 0, 1), ("explicit", &explicit, 31, 0)] {
        let module = emit_with(&words, widths, &format!("mesh_s3_param31_{tag}")).expect("emit");
        let out = run3(&module, m0(4, 0), d0, d1);
        for n in 0..4 {
            assert_eq!(row_lane(&out, l0, n), half_row_of(d0, d1, n as u32));
            assert_eq!(row_lane(&out, l1, n), c_halves);
        }
    }
}

#[test]
fn mesh_param_location_and_split_refusals_by_name() {
    let split0 = exp_inst(32, 0xF, [20, 21, 22, 23], false);
    let split1 = exp_inst(33, 0xF, [20, 21, 22, 23], false);
    let cases: Vec<(Vec<[u32; 2]>, ParamWidths, &str)> = vec![
        (
            vec![split0],
            ParamWidths::with_half_rows([0]).with_param_locations([(0, 32)]),
            "param location",
        ),
        (
            vec![split0],
            ParamWidths::with_half_rows([0]).with_param_locations([(0, 1), (0, 2)]),
            "param location",
        ),
        (
            vec![
                exp_inst(32, 0x3, [20, 21, 0, 0], false),
                exp_inst(33, 0x3, [20, 21, 0, 0], false),
            ],
            ParamWidths::default().with_param_locations([(0, 4), (1, 4)]),
            "param location conflict",
        ),
        (
            vec![split0],
            ParamWidths::with_half_rows([0]).with_split_half_row_targets([(0, 0)]),
            "split half row conflict",
        ),
        (
            vec![split0, split1],
            ParamWidths::with_half_rows([0, 1]).with_split_half_row_targets([(0, 5), (1, 5)]),
            "split half row conflict",
        ),
        (
            vec![exp_inst(32, 0x3, [20, 21, 0, 0], false)],
            ParamWidths::with_half_rows([0]).with_split_half_row_targets([(0, 2)]),
            "split half row",
        ),
        (
            vec![split0],
            ParamWidths::with_half_rows([0]).with_split_half_row_targets([(0, 32)]),
            "split half row",
        ),
    ];
    for (exports, widths, want) in cases {
        assert_eq!(
            refuse_with(&split_mesh_words(&exports), &widths),
            want,
            "{exports:x?}"
        );
    }
}

/// `gfxstage --mesh`'s consecutive-split demo pair (#437), word for word
/// (`bin/gfxstage/f16split.rs`: `consecutive_split_mesh_words` / `consecutive_split_pixel_words`;
/// change both): exports `param0` (`Loc 0, 1`) and `param1` (`Loc 2, 3`) across two
/// disjoint triangles and reads all 16 halves back in the pixel stage.
#[test]
fn the_consecutive_split_demo_pair_carries_sixteen_halves() {
    use super::half_export::widen;
    use super::half_interp::{p1ll, p2h};
    let mut mw = demo_split_mesh_words();
    let tail_start = mw.len() - 4;
    let tail = mw.split_off(tail_start);
    mw.extend(exp_inst(32, 0xF, [14, 17, 18, 19], false));
    mw.extend(tail);

    let widths = ParamWidths::pack_locations([(0, true, true), (1, true, true)]).expect("pack");
    check_param_link(&widths, &widths, &[0, 1]).expect("link");
    let (root, bindings) = (
        RootBlock::layout(&[RootShape::Constants(1)], false).expect("root"),
        [(0, SgprBinding::Constant { field: 0, dword: 0 })],
    );
    let shape = MeshShape {
        group_size: 32,
        max_vertices: 6,
        max_primitives: 2,
        topology: MeshTopology::Triangles,
        lds_bytes: 0,
    };
    let program = build(&mw, false);
    let mesh = emit_mesh_root_with(
        &program,
        &io_of(&program),
        &root,
        &bindings,
        shape,
        MeshOptions { flip_y: true },
        &widths,
    )
    .expect("mesh");
    dump_module("mesh_consecutive_split_demo", &mesh.words);

    let mut memory = std::collections::BTreeMap::new();
    let out = eval_spirv_stage_wave(&mesh.words, &[6 | (2 << 12)], 32, &mut memory, &[]);
    assert_eq!(counts(&out), (6, 2));
    let triangles = [[0x7BFF_0001u32, 0x03FF_FBFF], [0xBC00_3C00, 0x4000_3555]];
    let second = [0x0001_3C00u32, 0x4000_FBFF];
    let widened = |d: u32| [widen(d & 0xFFFF), widen(d >> 16)];
    let mut rows = Vec::new();
    for n in 0..6 {
        let [x0, x1] = triangles[n / 3];
        let first: Vec<u32> = [widened(x0), widened(x1)].concat();
        let want2: Vec<u32> = [widened(second[0]), widened(second[1])].concat();
        assert_eq!(row_lane(&out, 0, n), first[..], "loc 0 vertex {n}");
        assert_eq!(row_lane(&out, 1, n), want2[..], "loc 1 vertex {n}");
        assert_eq!(row_lane(&out, 2, n), first[..], "loc 2 vertex {n}");
        assert_eq!(row_lane(&out, 3, n), want2[..], "loc 3 vertex {n}");
        rows.push((first, want2));
    }

    let mut pw = Vec::new();
    for (row, regs) in [
        (0u32, [(3, 4), (5, 6), (7, 8), (9, 10)]),
        (1u32, [(11, 12), (13, 14), (15, 16), (17, 18)]),
    ] {
        for (chan, (d, t)) in regs.into_iter().enumerate() {
            let chan = chan as u32;
            pw.extend(p1ll(d, row, chan, 0, 0));
            pw.extend(p2h(d, row, chan, 0, 1, d, false));
            pw.extend(p1ll(t, row, chan, 1, 0));
            pw.extend(p2h(d, row, chan, 1, 1, t, true));
        }
    }
    let exp_f = |target, en, v, compr, done: bool| {
        let mut e = exp_inst(target, en, v, compr);
        e[0] |= u32::from(done) << 11;
        e
    };
    pw.extend(exp_f(0, 0xF, [3, 5, 0, 0], true, false));
    pw.extend(exp_f(1, 0xF, [7, 9, 0, 0], true, false));
    pw.extend(exp_f(2, 0xF, [11, 13, 0, 0], true, false));
    pw.extend(exp_f(3, 0xF, [15, 17, 0, 0], true, true));
    pw.push(S_ENDPGM);

    let pixel = build(&pw, false);
    let pinputs: Vec<(Value, Input)> = [(0u8, 0u8), (1, 1)]
        .into_iter()
        .filter_map(|(reg, idx)| {
            let (_, value) = pixel.inputs.iter().find(|(r, _)| *r == Reg::V(reg))?;
            Some((
                *value,
                Input::Barycentric {
                    kind: crate::io::Barycentric::PerspectiveCenter,
                    index: idx,
                },
            ))
        })
        .collect();
    let pio = Io {
        inputs: pinputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let fragment = emit_fragment_root_with(
        &pixel,
        &pio,
        &RootBlock::layout(&[], false).expect("empty root"),
        &[],
        &widths,
    )
    .expect("fragment");
    dump_module("mesh_consecutive_split_demo_pixel", &fragment.words);
    for t in 0..2 {
        let (first, second) = &rows[3 * t];
        let interpolant = [
            (30, 0, first.clone().try_into().unwrap()),
            (30, 1, second.clone().try_into().unwrap()),
            (30, 2, first.clone().try_into().unwrap()),
            (30, 3, second.clone().try_into().unwrap()),
        ];
        let colours = eval_spirv_stage(&fragment.words, &[], &mut memory, &interpolant);
        assert_eq!(colours[&(30, 0)], first[..], "target 0 triangle {t}");
        assert_eq!(colours[&(30, 1)], second[..], "target 1 triangle {t}");
        assert_eq!(colours[&(30, 2)], first[..], "target 2 triangle {t}");
        assert_eq!(colours[&(30, 3)], second[..], "target 3 triangle {t}");
    }
}

#[test]
fn multi_wave_lane_local_mesh_hoists_masked_lane_id_and_bit_mask() {
    // Multi-wave (group_size = 64, wave = 32) lane-local mesh shader with a
    // join block. The entry block must hoist LocalInvocationIndex once and
    // mask it by 31 (mesh lane_mask()), and leave lane_bit_mask un-emitted
    // because no integer-pair bit-test runs.
    let w = join_lds_words(false, 0, &write_own_slot(), 63, false);
    let shape = lds_shape(64);
    let module = emit_group(&w, false, io_of_wave, shape, "mesh_hoist_masked_lane_id");
    validate_vulkan_spirv("mesh_hoist_masked_lane_id", &module.words);

    let insts = instructions(&module.words);
    let main_id = insts
        .iter()
        .find_map(|&(op, ops)| (op == OP_ENTRY_POINT).then(|| ops[1]))
        .expect("entry point id");
    let mut in_main = false;
    let mut in_entry = false;
    let mut entry_insts = Vec::new();
    for &(op, ops) in &insts {
        if op == OP_FUNCTION && ops.len() >= 4 && ops[1] == main_id {
            in_main = true;
            continue;
        }
        if !in_main {
            continue;
        }
        if op == OP_LABEL {
            if in_entry {
                break;
            }
            in_entry = true;
            continue;
        }
        if !in_entry {
            continue;
        }
        if matches!(
            op,
            OP_BRANCH | OP_BRANCH_CONDITIONAL | OP_SWITCH | OP_RETURN | OP_UNREACHABLE
        ) {
            break;
        }
        entry_insts.push((op, ops));
    }

    let u32_type = type_32(&insts, 21);
    let c31 = constant_id(&insts, u32_type, 31);
    let c1 = constant_id(&insts, u32_type, 1);
    // Find LocalInvocationIndex variable (BuiltIn 29).
    let local_idx_var = insts
        .iter()
        .find_map(|&(op, ops)| {
            (op == OP_DECORATE && ops.len() >= 3 && ops[1] == 11 && ops[2] == 29).then(|| ops[0])
        })
        .expect("LocalInvocationIndex built-in");
    let raw_lane_id = entry_insts
        .iter()
        .find_map(|&(op, ops)| (op == OP_LOAD && ops[2] == local_idx_var).then(|| ops[1]))
        .expect("hoisted LocalInvocationIndex load in entry block");
    let masked_lane_id = entry_insts
        .iter()
        .find_map(|&(op, ops)| {
            (op == OP_BITWISE_AND && ops[2] == raw_lane_id && ops[3] == c31).then(|| ops[1])
        })
        .expect("hoisted lane_mask() reduction in entry block");
    // No unused lane_bit_mask should be emitted when no integer bit-test runs.
    assert!(
        !insts.iter().any(|&(op, ops)| op == OP_SHIFT_LEFT_LOGICAL
            && ops[2] == c1
            && ops[3] == masked_lane_id),
        "unused lane_bit_mask must not be emitted in mesh without bit-tests"
    );
    // `mesh_sendmsg` compares the hoisted masked lane id against 0.
    assert!(
        insts
            .iter()
            .any(|&(op, ops)| op == OP_I_EQUAL
                && (ops[2] == masked_lane_id || ops[3] == masked_lane_id)),
        "mesh_sendmsg reuses hoisted masked lane id"
    );
}
