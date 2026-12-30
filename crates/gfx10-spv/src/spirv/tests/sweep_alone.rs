//! Each instruction alone, in every stage: it may be refused, and it must never panic.
//!
//! The declarations of a module are made from a scan of its instructions, so an emitter that
//! takes an optional type, constant or helper for granted only fails when nothing else in the
//! program has declared it. A program that holds one instruction finds that.

use std::panic::{AssertUnwindSafe, catch_unwind};

use super::image::{mimg_word0_op, mimg_word1, push_root_constants};
use super::*;
use crate::spirv::{EmitOptions, F32DenormMode, MeshOptions, MeshShape, MeshTopology};

/// The instruction under test as dwords, one entry for each form of each opcode.
fn forms() -> Vec<(&'static str, u32, Vec<u32>)> {
    let mut forms = Vec::new();
    let mut add = |encoding, opcode, words: Vec<u32>| forms.push((encoding, opcode, words));
    for op in 0..0x80 {
        add("sop2", op, vec![0x8000_0000 | op << 23 | 20 << 16 | 1 << 8]);
        add("sopc", op, vec![0xBF00_0000 | op << 16 | 1 << 8]);
    }
    for op in 0..0x20 {
        add("sopk", op, vec![0xB000_0000 | op << 23 | 20 << 16 | 1]);
    }
    for op in 0..0x100 {
        add("sop1", op, vec![0xBE80_0000 | 20 << 16 | op << 8]);
        add("vop1", op, vec![0x7E00_0000 | 20 << 17 | op << 9 | 256]);
        add("vopc", op, vec![0x7C00_0000 | op << 17 | 1 << 9 | 256]);
        // SMEM from s[0:1] with no offset register.
        add(
            "smem",
            op,
            vec![0xF400_0000 | op << 18 | 20 << 6, 0x7D << 25],
        );
        add("ds", op, vec![0xD800_0000 | op << 18, 0x1402_0100]);
        let high = (op >> 7) << 25 | (op & 0x7F) << 18;
        add("mubuf", op, vec![0xE000_0000 | high, 0x8001_1400]);
    }
    for op in 0..0x3E {
        add("vop2", op, vec![op << 25 | 20 << 17 | 1 << 9 | 256]);
    }
    for op in 0..0x400 {
        let sources = 256 | 257 << 9 | 258 << 18;
        add("vop3", op, vec![0xD400_0000 | op << 16 | 20, sources]);
    }
    for op in 0..0x80 {
        let sources = 256 | 257 << 9 | 258 << 18 | 3 << 27;
        add(
            "vop3p",
            op,
            vec![0xCC00_0000 | op << 16 | 1 << 14 | 20, sources],
        );
        for segment in 0..3 {
            let w0 = 0xDC00_0000 | op << 18 | segment << 14;
            add("flat", op, vec![w0, 0x147D_0100]);
        }
    }
    for op in 0..0x10 {
        let w0 = 0xE800_0000 | (op & 7) << 16 | 22 << 19;
        add("mtbuf", op, vec![w0, 0x8001_1400 | (op >> 3) << 21]);
    }
    for op in 0..4 {
        add("vintrp", op, vec![0xC800_0000 | 20 << 18 | op << 16]);
    }
    for op in 0..0x100 {
        for dim in 0..8 {
            for (dmask, d16, a16, unorm) in [
                (0x1, false, false, false),
                (0x3, false, false, false),
                (0xF, false, false, true),
                (0x1, true, true, false),
                (0xF, false, true, false),
            ] {
                // Data from v20, address from v0, T# in s[0:7], S# in s[8:11].
                let w0 = mimg_word0_op(op, dim, dmask, unorm);
                let w1 = mimg_word1(20, 0, 0, a16) | 2 << 21 | u32::from(d16) << 31;
                add("mimg", op, vec![w0, w1]);
            }
        }
    }
    forms
}

#[derive(Clone, Copy, Debug)]
enum Stage {
    Compute,
    Vertex,
    Fragment,
    Mesh,
}

/// How the program around the instruction is built and emitted.
#[derive(Clone, Copy)]
struct Variant {
    stage: Stage,
    wave64: bool,
    /// The address registers come from scalar inputs, not from literals, and the module is
    /// emitted for hardware FTZ: other paths through the same emitters.
    other: bool,
}

const fn variant(stage: Stage, wave64: bool, other: bool) -> Variant {
    Variant {
        stage,
        wave64,
        other,
    }
}

/// LDS for the stages that have it, so that `ds_*` is emitted and not refused.
const LDS_BYTES: u32 = 4096;

/// The words of the whole program around `instruction`.
fn surround(variant: Variant, instruction: &[u32]) -> Vec<u32> {
    let mut words = Vec::new();
    if matches!(variant.stage, Stage::Mesh) {
        // `s_mov_b32 m0, s2`, `GS_ALLOC_REQ` and `v_mbcnt_lo_u32_b32 v1`.
        words.extend([0xBEFC_0302, 0xBF90_0009, 0xD765_0001, 128 << 9 | 193]);
    }
    for register in 0..16u32 {
        // `v_mov_b32` from a literal, or from s12 and s13.
        if variant.other {
            words.push(0x7E00_0200 | register << 17 | (12 + register % 2));
        } else {
            words.extend([0x7E00_02FF | register << 17, 0]);
        }
    }
    // SCC and s20:s21 are defined, for the instructions that read them:
    // `s_cmp_eq_u32 s12, s12` and two `s_mov_b32`.
    words.extend([0xBF06_0C0C, 0xBE94_030C, 0xBE95_030D]);
    words.extend(instruction);
    if matches!(variant.stage, Stage::Mesh) {
        // `pos0`, then one primitive's connectivity.
        words.extend([0xF800_00CF, 0x0302_0100, 0xF800_0141, 0x0000_000E]);
    }
    words.push(0xBF81_0000);
    words
}

fn emits(variant: Variant, program: &Program) -> bool {
    let (root, bindings) = push_root_constants(14);
    let io = no_io();
    let mut options = EmitOptions::default();
    if variant.other {
        options = options.with_f32_denorm_mode(F32DenormMode::HardwareFtz32);
    }
    match variant.stage {
        Stage::Compute => {
            let lds = LDS_BYTES;
            emit_compute_root_with(program, &io, &root, &bindings, [1, 1, 1], lds, options).is_ok()
        }
        Stage::Vertex => {
            let vertex = VertexOptions::default();
            let widths = ParamWidths::default();
            emit_vertex_root_with_options(program, &io, &root, &bindings, vertex, &widths, options)
                .is_ok()
        }
        Stage::Fragment => {
            let widths = ParamWidths::default();
            emit_fragment_root_with_options(program, &io, &root, &bindings, &widths, options)
                .is_ok()
        }
        Stage::Mesh => {
            let shape = MeshShape {
                group_size: 32,
                max_vertices: 3,
                max_primitives: 1,
                topology: MeshTopology::Triangles,
                lds_bytes: LDS_BYTES,
            };
            emit_mesh_root(
                program,
                &io,
                &root,
                &bindings,
                shape,
                MeshOptions::default(),
            )
            .is_ok()
        }
    }
}

fn sweep(variant: Variant) {
    let mut panics = std::collections::BTreeMap::new();
    let mut emitted = 0u32;
    for (encoding, opcode, instruction) in forms() {
        let words = surround(variant, &instruction);
        let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        // An opcode that this form does not have does not decode.
        let Ok(program) = crate::ir::build(&code, variant.wave64, 256) else {
            continue;
        };
        match catch_unwind(AssertUnwindSafe(|| emits(variant, &program))) {
            Ok(ok) => emitted += u32::from(ok),
            Err(payload) => {
                let message = payload
                    .downcast_ref::<String>()
                    .map(String::as_str)
                    .or_else(|| payload.downcast_ref::<&str>().copied())
                    .unwrap_or("panic");
                panics
                    .entry(format!("{encoding} {opcode:#x}: {message}"))
                    .or_insert(instruction);
            }
        }
    }
    assert!(panics.is_empty(), "{} panics: {panics:#x?}", panics.len());
    assert!(
        emitted > 300,
        "only {emitted} modules: the programs are wrong"
    );
}

// One test for each stage, so that they run at the same time.

#[test]
fn no_instruction_alone_panics_a_compute_emit() {
    sweep(variant(Stage::Compute, false, false));
}

#[test]
fn no_instruction_alone_panics_a_vertex_emit() {
    sweep(variant(Stage::Vertex, false, false));
}

#[test]
fn no_instruction_alone_panics_a_fragment_emit() {
    sweep(variant(Stage::Fragment, false, false));
}

#[test]
fn no_instruction_alone_panics_a_mesh_emit() {
    sweep(variant(Stage::Mesh, false, false));
}

#[test]
fn no_instruction_alone_panics_a_wave64_compute_emit() {
    sweep(variant(Stage::Compute, true, true));
}

#[test]
fn no_instruction_alone_panics_a_wave64_fragment_emit() {
    sweep(variant(Stage::Fragment, true, true));
}
