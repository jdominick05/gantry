//! Golden-digest guardrail for [`SPIRV_COMPILER_EPOCH`] and
//! [`SPIRV_BVH_EPOCH`].
//!
//! Each fixture emits a self-contained hand-encoded shader through a public
//! `*_with_options` entry point, verifies determinism across two consecutive
//! emissions, and compares a stable FNV-1a-64 digest of the emitted SPIR-V
//! words plus word count against the recorded golden constant.

use super::*;
use crate::io::{Barycentric, Input, Io};
use crate::ir::Reg;

const S_ENDPGM: u32 = 0xBF81_0000;
const M0: u32 = 124;
const ALL_ONES: u32 = 193;
const NO_EXPORT: u32 = 0;
const BVH_OP: u32 = 0xE6;
const BVH64_OP: u32 = 0xE7;

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn vintrp(op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32) -> u32 {
    0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
}

const fn exp_inst(target: u32, en: u32, v: [u32; 4], compr: bool, done: bool) -> [u32; 2] {
    let w0 = 0xF800_0000 | ((done as u32) << 11) | ((compr as u32) << 10) | (target << 4) | en;
    [w0, (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0]]
}

const fn sendmsg(imm: u32) -> u32 {
    0xBF90_0000 | imm
}

const fn mbcnt_lo(vdst: u32, mask: u32) -> [u32; 2] {
    [0xD765_0000 | vdst, (128 << 9) | mask]
}

fn mimg_bvh(op: u32, vdata: u32, vaddr0: u32, srsrc: u32, a16: bool) -> [u32; 2] {
    let w0 = 0xF000_0000
        | ((op & 0x7F) << 18)
        | (1 << 15) // r128
        | (1 << 12) // unorm
        | (0xF << 8) // dmask:0xf
        | ((op >> 7) & 1);
    let w1 = (u32::from(a16) << 30) | ((srsrc >> 2) << 16) | (vdata << 8) | vaddr0;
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

/// Dependency-free, stable FNV-1a-64 digest over the little-endian SPIR-V word
/// count (`u64`) followed by every SPIR-V word in little-endian byte order.
fn fnv1a64_spirv(words: &[u32]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    let mut hash = OFFSET_BASIS;
    for byte in (words.len() as u64).to_le_bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(PRIME);
    }
    for &word in words {
        for byte in word.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(PRIME);
        }
    }
    hash
}

fn emit_compute_fixture() -> SpirvModule {
    let program = build(&TEXLOAD_WORDS, false);
    emit_compute_with_options(
        &program,
        &texload_io(&program),
        4,
        [48, 1, 1],
        0,
        EmitOptions::default(),
    )
    .expect("emit compute epoch fixture")
}

fn emit_vertex_fixture() -> SpirvModule {
    let mut words = vec![
        0xF404_0100u32, // s_load_dwordx2 s[4:5], s[0:1], null
        0xFA00_0000,
        0x7E0A_0280, // v_mov_b32 v5, 0
        0xDC30_8000, // global_load_dword v6, v5, s[4:5]
        0x0604_0005,
        0x0604_0402, // v_add_f32 v2, s2, v2
        0x7E08_02F2, // v_mov_b32 v4, 1.0
    ];
    words.extend_from_slice(&exp_inst(12, 0xF, [2, 3, 6, 4], false, true));
    words.extend_from_slice(&exp_inst(32, 0x3, [0, 1, 0, 0], false, false));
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
        .expect("vertex root layout");
    let bindings = [
        (0u8, SgprBinding::TableLo { field: 0, range: 0 }),
        (1u8, SgprBinding::TableHi { field: 0, range: 0 }),
        (2u8, SgprBinding::Constant { field: 1, dword: 0 }),
    ];
    emit_vertex_root_with_options(
        &program,
        &io,
        &root,
        &bindings,
        VertexOptions { flip_y: false },
        &ParamWidths::default(),
        EmitOptions::default(),
    )
    .expect("emit vertex epoch fixture")
}

fn emit_fragment_fixture() -> SpirvModule {
    let mut words = vec![
        vintrp(0, 8, 0, 0, 0),  // v_interp_p1_f32 v8, v0, attr0.x
        vintrp(1, 8, 0, 0, 1),  // v_interp_p2_f32 v8, v1, attr0.x
        vintrp(0, 9, 1, 1, 2),  // v_interp_p1_f32 v9, v2, attr1.y
        vintrp(1, 9, 1, 1, 3),  // v_interp_p2_f32 v9, v3, attr1.y
        vintrp(0, 10, 2, 2, 4), // v_interp_p1_f32 v10, v4, attr2.z
        vintrp(1, 10, 2, 2, 5), // v_interp_p2_f32 v10, v5, attr2.z
        vintrp(2, 11, 3, 3, 2), // v_interp_mov_f32 v11, p0, attr3.w
        vintrp(2, 12, 3, 1, 2), // v_interp_mov_f32 v12, p0, attr3.y
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, [8, 9, 10, 11], false, false));
    words.extend_from_slice(&exp_inst(1, 0xD, [8, 12, 0, 0], true, false));
    words.extend_from_slice(&exp_inst(2, 0xF, [7, 7, 7, 7], false, false));
    words.extend_from_slice(&exp_inst(8, 0x1, [6, 0, 0, 0], false, true));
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
    let root = RootBlock::layout(&[], false).expect("fragment root layout");
    emit_fragment_root_with_options(
        &program,
        &io,
        &root,
        &[],
        &ParamWidths::default(),
        EmitOptions::default(),
    )
    .expect("emit fragment epoch fixture")
}

fn emit_mesh_fixture() -> SpirvModule {
    let mut words = vec![sop1(3, M0, 2), sendmsg(9)];
    words.extend(mbcnt_lo(1, ALL_ONES));
    words.extend([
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
    words.extend_from_slice(&exp_inst(12, 0xF, [2, 3, 4, 8], false, false));
    words.extend_from_slice(&exp_inst(32, 0xF, [2, 3, 4, 8], false, false));
    words.extend_from_slice(&exp_inst(
        20,
        0x1,
        [14, NO_EXPORT, NO_EXPORT, NO_EXPORT],
        false,
        false,
    ));
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let root = RootBlock::layout(&[RootShape::Constants(1)], false).expect("mesh root layout");
    let bindings = [(2, SgprBinding::Constant { field: 0, dword: 0 })];
    let shape = MeshShape {
        group_size: 32,
        max_vertices: 8,
        max_primitives: 4,
        topology: MeshTopology::Triangles,
        lds_bytes: 0,
    };
    emit_mesh_root_with_options(
        &program,
        &no_io(),
        &root,
        &bindings,
        shape,
        MeshOptions::default(),
        &ParamWidths::default(),
        EmitOptions::default(),
    )
    .expect("emit mesh epoch fixture")
}

fn bvh_fixture_words() -> Vec<u32> {
    let mut words = Vec::new();
    for (i, word) in [0x1000u32, 0, 15, 0x8000_0000].into_iter().enumerate() {
        let s = 4 + i as u32;
        words.push(0xBE80_03FF | (s << 16)); // s_mov_b32 s, lit
        words.push(word);
    }
    for reg in 1..=12u32 {
        words.push(0x7E00_0280 | (reg << 17)); // v_mov_b32 v, 0
    }
    words.extend_from_slice(&mimg_bvh(BVH_OP, 16, 1, 4, false));
    words.extend_from_slice(&mimg_bvh(BVH64_OP, 20, 1, 4, true));
    words.push(S_ENDPGM);
    words
}

fn emit_bvh_stub_fixture() -> SpirvModule {
    let program = build(&bvh_fixture_words(), false);
    emit_compute_with_options(
        &program,
        &no_io(),
        0,
        [32, 1, 1],
        0,
        EmitOptions::default().with_bvh_mode(BvhMode::StubMiss),
    )
    .expect("emit bvh stub epoch fixture")
}

fn emit_bvh_software_fixture() -> SpirvModule {
    let program = build(&bvh_fixture_words(), false);
    emit_compute_with_options(
        &program,
        &no_io(),
        0,
        [32, 1, 1],
        0,
        EmitOptions::default().with_bvh_mode(BvhMode::Software(BvhSpec::rdna2_public_spec())),
    )
    .expect("emit bvh software epoch fixture")
}

/// Scalar, format and typed buffer loads through a V# in user data.
fn emit_buffer_load_fixture() -> SpirvModule {
    const NULL: u32 = crate::gfx10::NULL as u32;
    let store = |vdata: u32| [0xE000_2000 | (0x1C << 18), (NULL << 24) | (vdata << 8)];
    let mut words = vec![
        0xF420_0000 | (8 << 6), // s_buffer_load_dword s8, s[0:3], 4
        0xFA00_0004,
        vop1(1, 8, 8), // v_mov_b32 v8, s8
    ];
    words.extend(store(8));
    words.extend([0xE000_2000, (NULL << 24) | (4 << 8)]); // buffer_load_format_x v4
    words.extend(store(4));
    // tbuffer_load_format_xyzw v4..v7, 32_32_32_32_UINT
    words.extend([
        0xE800_2000 | (75 << 19) | (3 << 16),
        (NULL << 24) | (4 << 8),
    ]);
    words.extend(store(7));
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let io = Io {
        inputs: vec![(input_of(&program, Reg::V(0)), Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    emit_compute_with_options(&program, &io, 4, [32, 1, 1], 0, EmitOptions::default())
        .expect("emit buffer load epoch fixture")
}

/// The packed byte dot products, plain, with `clamp` and swapped halves, and
/// accumulating, then the 64-bit right shift.
fn emit_dot_fixture() -> SpirvModule {
    let store = |data: u32, slot: u32| [0xDC70_8000 | 4 * slot, (data << 8) | 10];
    let mut words = vec![
        vop1(1, 1, 2), // v_mov_b32 v1, s2
        vop1(1, 2, 3),
        vop1(1, 3, 4),
        vop1(1, 10, 0x80),
        // v_dot4_i32_i8 v4, v1, v2, v3
        0xCC16_4004,
        (3 << 27) | (259 << 18) | (258 << 9) | 257,
        // v_dot4_i32_i8 v5, v1, v2, v3 op_sel:[0,1,0] op_sel_hi:[1,0,1] clamp
        0xCC16_D005,
        (1 << 27) | (259 << 18) | (258 << 9) | 257,
        (0x0d << 25) | (4 << 17) | (2 << 9) | 257, // v_dot4c_i32_i8 v4, v1, v2
        // v_lshrrev_b64 v[6:7], v1, v[2:3]
        0xD700_0006,
        (258 << 9) | 257,
    ];
    for (slot, data) in (0..).zip([4, 5, 6, 7]) {
        words.extend(store(data, slot));
    }
    words.push(S_ENDPGM);
    let program = build(&words, false);
    emit_compute(&program, &no_io(), 5, [1, 1, 1]).expect("emit dot epoch fixture")
}

struct GoldenFixture {
    name: &'static str,
    epoch_const: &'static str,
    expected_digest: u64,
    emit: fn() -> SpirvModule,
}

const GOLDEN_DIGESTS: &[GoldenFixture] = &[
    GoldenFixture {
        name: "compute",
        epoch_const: "SPIRV_COMPILER_EPOCH",
        expected_digest: 0x4502_9610_fef2_52a1,
        emit: emit_compute_fixture,
    },
    GoldenFixture {
        name: "dot_products",
        epoch_const: "SPIRV_COMPILER_EPOCH",
        expected_digest: 0x05d4_fb39_0370_19ec,
        emit: emit_dot_fixture,
    },
    GoldenFixture {
        name: "vertex",
        epoch_const: "SPIRV_COMPILER_EPOCH",
        expected_digest: 0x5d8e_f654_0fee_b36d,
        emit: emit_vertex_fixture,
    },
    GoldenFixture {
        name: "fragment",
        epoch_const: "SPIRV_COMPILER_EPOCH",
        expected_digest: 0x0c51_229f_d491_695e,
        emit: emit_fragment_fixture,
    },
    GoldenFixture {
        name: "mesh",
        epoch_const: "SPIRV_COMPILER_EPOCH",
        expected_digest: 0x9f4d_8fa0_2a0c_f17c,
        emit: emit_mesh_fixture,
    },
    GoldenFixture {
        name: "buffer_load",
        epoch_const: "SPIRV_COMPILER_EPOCH",
        expected_digest: 0xbbf9_2169_a5d4_4809,
        emit: emit_buffer_load_fixture,
    },
    GoldenFixture {
        name: "bvh_stub",
        epoch_const: "SPIRV_BVH_EPOCH",
        expected_digest: 0xb063_13ea_9111_4451,
        emit: emit_bvh_stub_fixture,
    },
    GoldenFixture {
        name: "bvh_software",
        epoch_const: "SPIRV_BVH_EPOCH",
        expected_digest: 0x9388_715b_3725_cbd4,
        emit: emit_bvh_software_fixture,
    },
];

#[test]
fn epoch_constants_are_reexported_and_nonzero() {
    const {
        assert!(crate::SPIRV_COMPILER_EPOCH >= 1);
        assert!(crate::SPIRV_BVH_EPOCH >= 1);
        assert!(crate::SPIRV_COMPILER_EPOCH == crate::spirv::SPIRV_COMPILER_EPOCH);
        assert!(crate::SPIRV_BVH_EPOCH == crate::spirv::SPIRV_BVH_EPOCH);
    }
}

#[test]
fn fnv1a64_spirv_is_order_and_length_sensitive() {
    assert_ne!(fnv1a64_spirv(&[]), fnv1a64_spirv(&[0]));
    assert_ne!(fnv1a64_spirv(&[1, 2]), fnv1a64_spirv(&[2, 1]));
    assert_eq!(
        fnv1a64_spirv(&[0x0723_0203, 0x0001_0600]),
        fnv1a64_spirv(&[0x0723_0203, 0x0001_0600])
    );
}

#[test]
fn spirv_epoch_golden_digests_and_determinism() {
    let mut mismatches = Vec::new();
    for fixture in GOLDEN_DIGESTS {
        let first = (fixture.emit)();
        let second = (fixture.emit)();
        assert_eq!(
            first.words[0], MAGIC,
            "fixture `{}` emitted invalid SPIR-V magic",
            fixture.name
        );
        assert_eq!(
            first.words[1], VERSION,
            "fixture `{}` emitted unexpected SPIR-V version",
            fixture.name
        );
        assert_eq!(
            first.words, second.words,
            "fixture `{}` emission is non-deterministic across repeated calls",
            fixture.name
        );
        let actual = fnv1a64_spirv(&first.words);
        if actual != fixture.expected_digest {
            mismatches.push(format!(
                "  - `{}`: expected {:#018x}, got {:#018x} ({} words) — bump `{}`",
                fixture.name,
                fixture.expected_digest,
                actual,
                first.words.len(),
                fixture.epoch_const,
            ));
        }
    }
    assert!(
        mismatches.is_empty(),
        "SPIR-V golden digest mismatch(es):\n{}\n\
         If intentional, bump the named epoch constant(s) in \
         crates/gfx10-spv/src/spirv/mod.rs and update GOLDEN_DIGESTS in \
         crates/gfx10-spv/src/spirv/tests/epoch.rs.",
        mismatches.join("\n"),
    );
}
