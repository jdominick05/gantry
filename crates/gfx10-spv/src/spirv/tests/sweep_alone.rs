//! Each instruction alone, in every stage: a module or a refusal by name, never a panic.
//!
//! The declarations of a module are made from a scan of its instructions, so an emitter that
//! takes an optional type, constant or helper for granted only fails when nothing else in the
//! program has declared it. A program that holds one instruction finds that.
//!
//! An instruction whose results nothing reads is left out of the module when it does nothing
//! else. So each one is emitted three times: with nothing after it, which declares nothing
//! further, and with its results read as data and as masks.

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
            for (dmask, d16, a16, unorm, glc) in [
                (0x1, false, false, false, false),
                (0x3, false, false, false, false),
                (0xF, false, false, true, false),
                (0x1, true, true, false, false),
                (0xF, false, true, false, false),
                (0x0, false, false, false, false),
                (0x2, false, false, false, false),
                // `glc` makes an image atomic return the old texel.
                (0x1, false, false, false, true),
                (0x3, false, false, false, true),
                (0xF, false, false, false, true),
            ] {
                // Data from v20, address from v0, T# in s[0:7], S# in s[8:11].
                let w0 = mimg_word0_op(op, dim, dmask, unorm) | u32::from(glc) << 13;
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

/// What reads the results of the instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reads {
    Nothing,
    Data,
    Masks,
}

/// The vector register that collects the results.
const RESULT: u32 = 31;

/// The instructions that fold everything `instruction` writes into v31. An SGPR is moved as a
/// dword, or selects as a mask.
fn read_results(writes: &[Reg], reads: Reads) -> Vec<u32> {
    let mut words = vec![0x7E00_0200 | RESULT << 17 | 128]; // `v_mov_b32 v31, 0`
    // `v_xor_b32 v31, source, v31`
    let fold = |source: u32| 0x1D << 25 | RESULT << 17 | RESULT << 9 | source;
    // SCC first: nothing here writes it.
    if writes.contains(&Reg::Scc) {
        words.extend([0x851E_8081, fold(30)]); // `s_cselect_b32 s30, 1, 0`
    }
    for &write in writes {
        match write {
            Reg::V(register) => words.push(fold(256 + u32::from(register))),
            Reg::S(register) if crate::spirv::is_exec_reg(write) || register == crate::ir::M0 => {}
            Reg::S(register) if reads == Reads::Data => words.push(fold(u32::from(register))),
            Reg::S(register) => words.extend([
                // `v_cndmask_b32_e64 v30, v24, v25, register`
                0xD501_001E,
                (256 + 24) | (256 + 25) << 9 | u32::from(register) << 18,
                fold(256 + 30),
            ]),
            _ => {}
        }
    }
    words
}

/// LDS for the stages that have it, so that `ds_*` is emitted and not refused.
const LDS_BYTES: u32 = 4096;

/// The words of the whole program around `instruction`, and the byte offset of `instruction`.
/// `after` leaves the results in v31, which the stage then puts out.
fn surround(variant: Variant, instruction: &[u32], after: &[u32]) -> (Vec<u32>, usize) {
    let mut words = Vec::new();
    if matches!(variant.stage, Stage::Mesh) {
        // `s_mov_b32 m0, s2`, `GS_ALLOC_REQ` and `v_mbcnt_lo_u32_b32 v1`.
        words.extend([0xBEFC_0302, 0xBF90_0009, 0xD765_0001, 128 << 9 | 193]);
    }
    // v0..v27: addresses from v0, and data, accumulators and old values from v20.
    for register in 0..28u32 {
        // `v_mov_b32` from a literal, or from s12 and s13.
        if variant.other {
            words.push(0x7E00_0200 | register << 17 | (12 + register % 2));
        } else {
            words.extend([0x7E00_02FF | register << 17, 0]);
        }
    }
    // SCC, s20:s21, VCC and M0 are defined, for the instructions that read them:
    // `s_cmp_eq_u32 s12, s12` and five `s_mov_b32`.
    words.extend([0xBF06_0C0C, 0xBE94_030C, 0xBE95_030D]);
    words.extend([0xBEEA_030C, 0xBEEB_030D, 0xBEFC_0380]);
    let offset = words.len() * 4;
    words.extend(instruction);
    words.extend(after);
    let result = RESULT * 0x0101_0101;
    match variant.stage {
        // `pos0`, then one primitive's connectivity.
        Stage::Mesh => {
            let position = if after.is_empty() {
                0x0302_0100
            } else {
                result
            };
            words.extend([0xF800_00CF, position, 0xF800_0141, 0x0000_000E]);
        }
        _ if after.is_empty() => {}
        // `ds_write_b32 v0, v31`, `exp pos0` and `exp mrt0`.
        Stage::Compute => words.extend([0xD834_0000, RESULT << 8]),
        Stage::Vertex => words.extend([0xF800_08CF, result]),
        Stage::Fragment => words.extend([0xF800_180F, result]),
    }
    words.push(0xBF81_0000);
    (words, offset)
}

fn build(variant: Variant, instruction: &[u32], after: &[u32]) -> Option<(Program, usize)> {
    let (words, offset) = surround(variant, instruction, after);
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = crate::ir::build(&code, variant.wave64, 256).ok()?;
    Some((program, offset))
}

fn emits(variant: Variant, program: &Program) -> Result<(), ShaderError> {
    let (root, bindings) = push_root_constants(14);
    let io = no_io();
    let mut options = EmitOptions::default();
    if variant.other {
        options = options.with_f32_denorm_mode(F32DenormMode::HardwareFtz32);
    }
    let module = match variant.stage {
        Stage::Compute => {
            let lds = LDS_BYTES;
            emit_compute_root_with(program, &io, &root, &bindings, [1, 1, 1], lds, options)
        }
        Stage::Vertex => {
            let vertex = VertexOptions::default();
            let widths = ParamWidths::default();
            emit_vertex_root_with_options(program, &io, &root, &bindings, vertex, &widths, options)
        }
        Stage::Fragment => {
            let widths = ParamWidths::default();
            emit_fragment_root_with_options(program, &io, &root, &bindings, &widths, options)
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
        }
    };
    module.map(drop)
}

/// Run the image instructions, or all the others, in one variant.
fn sweep(variant: Variant, images: bool) {
    let mut panics = std::collections::BTreeMap::new();
    let mut wrong_errors = std::collections::BTreeMap::new();
    let forms = forms()
        .into_iter()
        .filter(|(encoding, ..)| (*encoding == "mimg") == images);
    let mut emitted = [0u32; 3];
    for (encoding, opcode, mut instruction) in forms {
        let mut alone = build(variant, &instruction, &[]);
        let took_more = |(program, offset): &(Program, usize)| {
            program
                .blocks
                .iter()
                .flat_map(|block| &block.insts)
                .any(|inst| {
                    inst.machine.offset == *offset && inst.machine.words.len() > instruction.len()
                })
        };
        if alone.as_ref().is_none_or(took_more) {
            // It took the following word for its literal.
            instruction.push(0);
            alone = build(variant, &instruction, &[]);
        }
        // An opcode that this form does not have does not decode.
        let Some((alone, offset)) = alone else {
            continue;
        };
        let mut writes = Vec::new();
        for inst in alone.blocks.iter().flat_map(|block| &block.insts) {
            if inst.machine.offset == offset {
                writes.extend(inst.writes.iter().map(|&(reg, _)| reg));
            }
        }
        for reads in [Reads::Nothing, Reads::Data, Reads::Masks] {
            let read;
            let program = match reads {
                Reads::Nothing => &alone,
                _ if writes.is_empty() => continue,
                Reads::Masks if !writes.iter().any(|reg| matches!(reg, Reg::S(_))) => continue,
                _ => {
                    let after = read_results(&writes, reads);
                    let Some((program, _)) = build(variant, &instruction, &after) else {
                        continue;
                    };
                    read = program;
                    &read
                }
            };
            let case = format!("{encoding} {opcode:#x}, {reads:?} read");
            match catch_unwind(AssertUnwindSafe(|| emits(variant, program))) {
                Ok(Ok(())) => emitted[reads as usize] += 1,
                // A refusal names what is not supported; any other error is a bug.
                Ok(Err(ShaderError::Unsupported { .. })) => {}
                Ok(Err(error)) => {
                    wrong_errors
                        .entry(format!("{case}: {error}"))
                        .or_insert(instruction.clone());
                }
                Err(payload) => {
                    let message = payload
                        .downcast_ref::<String>()
                        .map(String::as_str)
                        .or_else(|| payload.downcast_ref::<&str>().copied())
                        .unwrap_or("panic");
                    panics
                        .entry(format!("{case}: {message}"))
                        .or_insert(instruction.clone());
                }
            }
        }
    }
    println!("modules with nothing, data and masks read: {emitted:?}");
    assert!(panics.is_empty(), "{} panics: {panics:#x?}", panics.len());
    assert!(
        wrong_errors.is_empty(),
        "{} errors that are not refusals: {wrong_errors:#x?}",
        wrong_errors.len()
    );
    assert!(
        emitted[0] > 300 && emitted[1] > 300 && (images || emitted[2] > 50),
        "only {emitted:?} modules: the programs are wrong"
    );
}

// One test for each stage, and the images apart, so that they run at the same time.
macro_rules! sweeps {
    ($($name:ident: $stage:ident, $wave64:literal, $other:literal, $images:literal;)*) => {
        $(
            #[test]
            fn $name() {
                sweep(variant(Stage::$stage, $wave64, $other), $images);
            }
        )*
    };
}

sweeps! {
    no_instruction_alone_panics_a_compute_emit: Compute, false, false, false;
    no_image_instruction_alone_panics_a_compute_emit: Compute, false, false, true;
    no_instruction_alone_panics_a_vertex_emit: Vertex, false, false, false;
    no_image_instruction_alone_panics_a_vertex_emit: Vertex, false, false, true;
    no_instruction_alone_panics_a_fragment_emit: Fragment, false, false, false;
    no_image_instruction_alone_panics_a_fragment_emit: Fragment, false, false, true;
    no_instruction_alone_panics_a_mesh_emit: Mesh, false, false, false;
    no_image_instruction_alone_panics_a_mesh_emit: Mesh, false, false, true;
    no_instruction_alone_panics_a_wave64_compute_emit: Compute, true, true, false;
    no_image_instruction_alone_panics_a_wave64_compute_emit: Compute, true, true, true;
    no_instruction_alone_panics_a_wave64_fragment_emit: Fragment, true, true, false;
    no_image_instruction_alone_panics_a_wave64_fragment_emit: Fragment, true, true, true;
}
