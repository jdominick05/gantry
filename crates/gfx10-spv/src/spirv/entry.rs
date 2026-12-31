//! Standalone SPIR-V emitters ([`emit`], [`emit_io`], [`emit_address_probe`])
//! and instruction operand / inline-constant helpers.

use super::{
    ADDRESSING_GLSL450, CAPABILITY_SHADER, DECORATION_LOCATION, EXECUTION_MODE_LOCAL_SIZE,
    EXECUTION_MODE_ORIGIN_UPPER_LEFT, MEMORY_MODEL_LOGICAL, OP_BRANCH, OP_CAPABILITY,
    OP_COMPOSITE_CONSTRUCT, OP_CONSTANT, OP_DECORATE, OP_ENTRY_POINT, OP_EXECUTION_MODE, OP_FADD,
    OP_FMUL, OP_FSUB, OP_FUNCTION, OP_FUNCTION_END, OP_LABEL, OP_LOAD, OP_MEMORY_MODEL, OP_RETURN,
    OP_STORE, OP_TYPE_FLOAT, OP_TYPE_FUNCTION, OP_TYPE_POINTER, OP_TYPE_VECTOR, OP_TYPE_VOID,
    OP_VARIABLE, STORAGE_OUTPUT, SpirvModule, Stage, Writer, valu_has_modifiers,
};
use crate::ShaderError;
use crate::gfx10::{Fields, Operand, inline_float};
use crate::io::{Io, Target};
use crate::ir::{Exit, Inst, Program, Reg, Value};
use std::collections::HashMap;

const MESH_ONLY: ShaderError = ShaderError::Unsupported {
    offset: 0,
    what: "mesh stage",
};

/// Translate one decoded program for `stage`.
///
/// Returns [`ShaderError::Unsupported`] for anything this slice does not
/// handle yet, so a caller can fall back instead of emitting a wrong module.
pub fn emit(program: &Program, stage: Stage) -> Result<SpirvModule, ShaderError> {
    if program.blocks.is_empty() {
        return Err(ShaderError::Malformed("program has no blocks"));
    }
    // Validate before emitting, so a partial module is never returned.
    for block in &program.blocks {
        if !block.phis.is_empty() {
            return Err(ShaderError::Unsupported {
                offset: block.offset,
                what: "phis",
            });
        }
        if let Some(inst) = block.insts.first() {
            return Err(ShaderError::Unsupported {
                offset: block.offset,
                what: inst.name(),
            });
        }
    }
    for block in &program.blocks {
        match block.exit {
            Exit::End | Exit::Jump(_) => {}
            Exit::Branch { .. } => {
                return Err(ShaderError::Unsupported {
                    offset: block.offset,
                    what: "conditional branch",
                });
            }
            Exit::Indirect => {
                return Err(ShaderError::Unsupported {
                    offset: block.offset,
                    what: "indirect branch",
                });
            }
        }
    }

    let mut writer = Writer::new();
    writer.op(OP_CAPABILITY, &[CAPABILITY_SHADER]);
    writer.op(OP_MEMORY_MODEL, &[MEMORY_MODEL_LOGICAL, ADDRESSING_GLSL450]);

    let main = writer.id();
    let mut entry = vec![stage.execution_model(), main];
    entry.extend(writer.string("main"));
    writer.op(OP_ENTRY_POINT, &entry);

    // A fragment entry point needs its origin; a compute entry point needs a
    // workgroup size. Without them the module is invalid Vulkan SPIR-V.
    match stage {
        Stage::Fragment => writer.op(OP_EXECUTION_MODE, &[main, EXECUTION_MODE_ORIGIN_UPPER_LEFT]),
        Stage::Compute => writer.op(
            OP_EXECUTION_MODE,
            &[main, EXECUTION_MODE_LOCAL_SIZE, 1, 1, 1],
        ),
        Stage::Vertex => {}
        // The mesh stage has its own entry point, `emit_mesh_root`.
        Stage::Mesh => return Err(MESH_ONLY),
    }

    let void = writer.id();
    writer.op(OP_TYPE_VOID, &[void]);
    let function_type = writer.id();
    writer.op(OP_TYPE_FUNCTION, &[function_type, void]);

    // Labels exist before the branches that name them.
    let labels: Vec<u32> = program.blocks.iter().map(|_| writer.id()).collect();

    writer.op(OP_FUNCTION, &[void, main, 0, function_type]);
    for (index, block) in program.blocks.iter().enumerate() {
        writer.op(OP_LABEL, &[labels[index]]);
        match block.exit {
            Exit::Jump(target) => {
                let target = labels
                    .get(target)
                    .copied()
                    .ok_or(ShaderError::Malformed("branch target is not a block"))?;
                writer.op(OP_BRANCH, &[target]);
            }
            Exit::End => writer.op(OP_RETURN, &[]),
            Exit::Branch { .. } | Exit::Indirect => unreachable!("checked above"),
        }
    }
    writer.op(OP_FUNCTION_END, &[]);

    Ok(SpirvModule {
        words: writer.finish(),
        texture: None,
        required_subgroup_size: None,
        lds_array_bytes: 0,
        uses_subgroup_shuffle: false,
        uses_subgroup_ballot: false,
        uses_subgroup_vote: false,
        uses_subgroup_arithmetic: false,
        bvh_loop_bound: super::BvhLoopBound::Off,
        loop_bound: super::LoopBound::Off,
    })
}

/// S2: emit a shader whose body is moves of literals and whose outputs are
/// the container's exports.
///
/// A console fragment shader that returns a constant is exactly this: the
/// compiler issues one `v_mov_b32` per channel and one `exp mrt<n>`. The
/// export instruction itself has no SPIR-V equivalent; `io.exports` carries
/// the values that leave the shader, so the emitter stores those.
pub fn emit_io(program: &Program, io: &Io, stage: Stage) -> Result<SpirvModule, ShaderError> {
    let block = match program.blocks.as_slice() {
        [block] => block,
        _ => {
            return Err(ShaderError::Unsupported {
                offset: program.blocks.first().map_or(0, |block| block.offset),
                what: "io shader with several blocks",
            });
        }
    };
    if !block.phis.is_empty() {
        return Err(ShaderError::Unsupported {
            offset: block.offset,
            what: "phis",
        });
    }
    if block.exit != Exit::End {
        return Err(ShaderError::Unsupported {
            offset: block.offset,
            what: "io shader that does not end",
        });
    }

    // Validate the body and collect every literal it needs, because the
    // constants must be declared before the function that uses them.
    let mut constants_used = vec![0u32]; // zero backs unwritten channels
    for inst in &block.insts {
        // S7c lowers DPP only in `emit_compute`; this one-block I/O emitter
        // has no shuffle, mask or bound select, so it refuses the modifier
        // rather than emitting the base move without it.
        if let Fields::Valu(value) = &inst.fields
            && value.dpp.is_some()
        {
            return Err(ShaderError::Unsupported {
                offset: block.offset,
                what: "valu dpp",
            });
        }
        if valu_has_modifiers(inst) {
            return Err(ShaderError::Unsupported {
                offset: block.offset,
                what: "valu modifier",
            });
        }
        let name = inst.name();
        match name {
            "v_mov_b32" | "s_mov_b32" => {
                let source = operands(inst)
                    .first()
                    .copied()
                    .ok_or(ShaderError::Unsupported {
                        offset: block.offset,
                        what: name,
                    })?;
                check_operand(inst, source, block.offset, &mut constants_used)?;
            }
            "v_add_f32" | "v_sub_f32" | "v_mul_f32" => {
                let sources = operands(inst);
                if sources.len() < 2 {
                    return Err(ShaderError::Unsupported {
                        offset: block.offset,
                        what: name,
                    });
                }
                for &source in &sources[..2] {
                    check_operand(inst, source, block.offset, &mut constants_used)?;
                }
            }
            name if name.starts_with("exp")
                || name.starts_with("s_endpgm")
                || name == "s_code_end" => {}
            name => {
                return Err(ShaderError::Unsupported {
                    offset: block.offset,
                    what: name,
                });
            }
        }
    }

    // One output variable per colour target, in first-use order.
    let mut outputs: Vec<(u32, u32)> = Vec::new(); // (location, variable id)
    for export in &io.exports {
        if export.compressed {
            return Err(ShaderError::Unsupported {
                offset: block.offset,
                what: "compressed export",
            });
        }
        match export.target {
            Target::Null => {}
            Target::Color(slot) => {
                let location = u32::from(slot);
                if !outputs.iter().any(|&(known, _)| known == location) {
                    outputs.push((location, 0));
                }
            }
            _ => {
                return Err(ShaderError::Unsupported {
                    offset: block.offset,
                    what: "export target",
                });
            }
        }
    }

    let mut writer = Writer::new();
    writer.op(OP_CAPABILITY, &[CAPABILITY_SHADER]);
    writer.op(OP_MEMORY_MODEL, &[MEMORY_MODEL_LOGICAL, ADDRESSING_GLSL450]);

    for output in &mut outputs {
        output.1 = writer.id();
    }
    let main = writer.id();
    let mut entry = vec![stage.execution_model(), main];
    entry.extend(writer.string("main"));
    entry.extend(outputs.iter().map(|&(_, id)| id));
    writer.op(OP_ENTRY_POINT, &entry);

    // A fragment entry point must state which origin its FragCoord uses; a
    // compute entry point needs a workgroup size.
    match stage {
        Stage::Fragment => {
            writer.op(OP_EXECUTION_MODE, &[main, EXECUTION_MODE_ORIGIN_UPPER_LEFT]);
        }
        Stage::Compute => {
            writer.op(
                OP_EXECUTION_MODE,
                &[main, EXECUTION_MODE_LOCAL_SIZE, 1, 1, 1],
            );
        }
        Stage::Vertex => {}
        // The mesh stage has its own entry point, `emit_mesh_root`.
        Stage::Mesh => return Err(MESH_ONLY),
    }

    // Decorations belong to the annotations section, before types and
    // variables; spirv-val rejects them anywhere else.
    for &(location, id) in &outputs {
        writer.op(OP_DECORATE, &[id, DECORATION_LOCATION, location]);
    }

    let void = writer.id();
    writer.op(OP_TYPE_VOID, &[void]);
    let float = writer.id();
    writer.op(OP_TYPE_FLOAT, &[float, 32]);
    let vec4 = writer.id();
    writer.op(OP_TYPE_VECTOR, &[vec4, float, 4]);
    let pointer = writer.id();
    writer.op(OP_TYPE_POINTER, &[pointer, STORAGE_OUTPUT, vec4]);
    let function_type = writer.id();
    writer.op(OP_TYPE_FUNCTION, &[function_type, void]);

    let mut constants: HashMap<u32, u32> = HashMap::new();
    for bits in constants_used {
        if !constants.contains_key(&bits) {
            let id = writer.id();
            writer.op(OP_CONSTANT, &[float, id, bits]);
            constants.insert(bits, id);
        }
    }

    for &(_, id) in &outputs {
        writer.op(OP_VARIABLE, &[pointer, id, STORAGE_OUTPUT]);
    }

    let label = writer.id();
    writer.op(OP_FUNCTION, &[void, main, 0, function_type]);
    writer.op(OP_LABEL, &[label]);

    // Emit the body in order; each written value gets the id of the
    // instruction (or constant) that produced it.
    let mut ids: HashMap<Value, u32> = HashMap::new();
    for inst in &block.insts {
        let name = inst.name();
        match name {
            "v_mov_b32" | "s_mov_b32" => {
                let source = operands(inst)[0];
                let id =
                    operand_id(source, inst, &ids, &constants).ok_or(ShaderError::Unsupported {
                        offset: block.offset,
                        what: "move source",
                    })?;
                for (_, value) in &inst.writes {
                    ids.insert(*value, id);
                }
            }
            "v_add_f32" | "v_sub_f32" | "v_mul_f32" => {
                let sources = operands(inst);
                let left = operand_id(sources[0], inst, &ids, &constants).ok_or(
                    ShaderError::Unsupported {
                        offset: block.offset,
                        what: "alu source",
                    },
                )?;
                let right = operand_id(sources[1], inst, &ids, &constants).ok_or(
                    ShaderError::Unsupported {
                        offset: block.offset,
                        what: "alu source",
                    },
                )?;
                let opcode = match name {
                    "v_add_f32" => OP_FADD,
                    "v_sub_f32" => OP_FSUB,
                    _ => OP_FMUL,
                };
                let id = writer.id();
                writer.op(opcode, &[float, id, left, right]);
                for (_, value) in &inst.writes {
                    ids.insert(*value, id);
                }
            }
            _ => {}
        }
    }

    for export in &io.exports {
        if matches!(export.target, Target::Null) {
            continue;
        }
        let location = match export.target {
            Target::Color(slot) => u32::from(slot),
            _ => 0,
        };
        let zero = *constants.get(&0).expect("zero constant");
        let mut channels = [zero; 4];
        for (channel, value) in export.values.iter().enumerate() {
            if let Some(value) = value {
                channels[channel] = *ids.get(value).ok_or(ShaderError::Unsupported {
                    offset: block.offset,
                    what: "export value",
                })?;
            }
        }
        let composite = writer.id();
        writer.op(
            OP_COMPOSITE_CONSTRUCT,
            &[
                vec4,
                composite,
                channels[0],
                channels[1],
                channels[2],
                channels[3],
            ],
        );
        let variable = outputs
            .iter()
            .find(|&&(known, _)| known == location)
            .map(|&(_, id)| id)
            .expect("output reserved");
        writer.op(OP_STORE, &[variable, composite]);
    }
    writer.op(OP_RETURN, &[]);
    writer.op(OP_FUNCTION_END, &[]);

    Ok(SpirvModule {
        words: writer.finish(),
        texture: None,
        required_subgroup_size: None,
        lds_array_bytes: 0,
        uses_subgroup_shuffle: false,
        uses_subgroup_ballot: false,
        uses_subgroup_vote: false,
        uses_subgroup_arithmetic: false,
        bvh_loop_bound: super::BvhLoopBound::Off,
        loop_bound: super::LoopBound::Off,
    })
}

pub(super) fn operands(inst: &Inst) -> &[Operand] {
    match &inst.fields {
        Fields::Valu(value) => value.src.as_slice(),
        Fields::Sop { src, .. } => src.as_slice(),
        _ => &[],
    }
}

/// Validate one operand and remember its literal, if it has one.
fn check_operand(
    inst: &Inst,
    operand: Operand,
    offset: usize,
    constants: &mut Vec<u32>,
) -> Result<(), ShaderError> {
    if let Some(bits) = inline_bits(&operand) {
        constants.push(bits);
        return Ok(());
    }
    let reg = match operand {
        Operand::Vector { reg, .. } => Reg::V(reg),
        Operand::Scalar { code, .. } => Reg::S(code),
        _ => {
            return Err(ShaderError::Unsupported {
                offset,
                what: "operand",
            });
        }
    };
    inst.read(reg).ok_or(ShaderError::Unsupported {
        offset,
        what: "operand value",
    })?;
    Ok(())
}

fn operand_id(
    operand: Operand,
    inst: &Inst,
    ids: &HashMap<Value, u32>,
    constants: &HashMap<u32, u32>,
) -> Option<u32> {
    if let Some(bits) = inline_bits(&operand) {
        return constants.get(&bits).copied();
    }
    let reg = match operand {
        Operand::Vector { reg, .. } => Reg::V(reg),
        Operand::Scalar { code, .. } => Reg::S(code),
        _ => return None,
    };
    let value = inst.read(reg)?;
    ids.get(&value).copied()
}

/// The unsigned 32-bit value an inline integer constant operand names:
/// `128..=192` -> `0..=64`, `193..=208` -> `-1..=-16` sign-extended to `u32`.
pub(crate) fn inline_int(code: u8) -> Option<u32> {
    match code {
        128..=192 => Some(u32::from(code) - 128),
        193..=208 => Some((-(i32::from(code) - 192)) as u32),
        _ => None,
    }
}

/// The literal an operand names, when it is an inline constant, a literal,
/// or the architectural `NULL` register (code 125, which always reads as 0).
/// Float codes 240-248 come from the decoder's table, which SP3 text shares.
pub(super) fn inline_bits(operand: &Operand) -> Option<u32> {
    match operand {
        Operand::Const(code) => {
            inline_int(*code).or_else(|| inline_float(*code).map(|(bits, _)| bits))
        }
        Operand::Literal(bits) => Some(*bits),
        Operand::Scalar {
            code: crate::gfx10::NULL,
            ..
        } => Some(0),
        _ => None,
    }
}

/// S3b1: a compute module that proves the physical-address path.
///
/// The shader reads a 64-bit address from an 8-byte push constant, converts
/// it with `OpConvertUToPtr`, loads a `u32` from that address, adds one and
/// stores it back. That is the shape every later memory instruction takes
/// (RFC 0004): descriptors are bytes, addresses are values, and the load is a
/// `PhysicalStorageBuffer` access.
///
/// This is scaffolding for the host check, not a translation of IR; S3b2
/// replaces it with `global_load_dword`/`global_store_dword` lowering.
pub fn emit_address_probe() -> SpirvModule {
    const OP_EXTENSION: u32 = 10;
    const OP_TYPE_INT: u32 = 21;
    const OP_TYPE_STRUCT: u32 = 30;
    const OP_MEMBER_DECORATE: u32 = 72;
    const OP_ACCESS_CHAIN: u32 = 65;
    const OP_CONVERT_U_TO_PTR: u32 = 120;
    const OP_IADD: u32 = 128;
    const CAPABILITY_INT64: u32 = 11;
    const CAPABILITY_PHYSICAL_STORAGE: u32 = 5347;
    const MEMORY_MODEL_PHYSICAL_STORAGE64: u32 = 5348;
    const ADDRESSING_PHYSICAL_STORAGE: u32 = 5349;
    const STORAGE_PUSH_CONSTANT: u32 = 9;

    const DECORATION_BLOCK: u32 = 2;
    const DECORATION_OFFSET: u32 = 35;
    const EXECUTION_MODE_LOCAL_SIZE: u32 = 17;

    let mut writer = Writer::new();
    writer.op(OP_CAPABILITY, &[CAPABILITY_SHADER]);
    writer.op(OP_CAPABILITY, &[CAPABILITY_INT64]);
    writer.op(OP_CAPABILITY, &[CAPABILITY_PHYSICAL_STORAGE]);
    let extension = writer.string("SPV_KHR_physical_storage_buffer");
    writer.op(OP_EXTENSION, &extension);

    writer.op(
        OP_MEMORY_MODEL,
        &[MEMORY_MODEL_PHYSICAL_STORAGE64, ADDRESSING_GLSL450],
    );

    let main = writer.id();
    // SPIR-V 1.4+ lists every global the entry point uses.
    let push = writer.id();
    let mut entry = vec![Stage::Compute.execution_model(), main];
    entry.extend(writer.string("main"));
    entry.push(push);
    writer.op(OP_ENTRY_POINT, &entry);
    writer.op(
        OP_EXECUTION_MODE,
        &[main, EXECUTION_MODE_LOCAL_SIZE, 1, 1, 1],
    );

    let push_type = writer.id();
    writer.op(OP_DECORATE, &[push_type, DECORATION_BLOCK]);
    writer.op(OP_MEMBER_DECORATE, &[push_type, 0, DECORATION_OFFSET, 0]);

    let void = writer.id();
    writer.op(OP_TYPE_VOID, &[void]);
    let u32_type = writer.id();
    writer.op(OP_TYPE_INT, &[u32_type, 32, 0]);
    let u64_type = writer.id();
    writer.op(OP_TYPE_INT, &[u64_type, 64, 0]);
    let one = writer.id();
    writer.op(OP_CONSTANT, &[u32_type, one, 1]);
    let zero = writer.id();
    writer.op(OP_CONSTANT, &[u32_type, zero, 0]);
    writer.op(OP_TYPE_STRUCT, &[push_type, u64_type]);
    let push_pointer = writer.id();
    writer.op(
        OP_TYPE_POINTER,
        &[push_pointer, STORAGE_PUSH_CONSTANT, push_type],
    );
    let push_value_pointer = writer.id();
    writer.op(
        OP_TYPE_POINTER,
        &[push_value_pointer, STORAGE_PUSH_CONSTANT, u64_type],
    );
    let value_pointer = writer.id();
    writer.op(
        OP_TYPE_POINTER,
        &[value_pointer, ADDRESSING_PHYSICAL_STORAGE, u32_type],
    );
    let function_type = writer.id();
    writer.op(OP_TYPE_FUNCTION, &[function_type, void]);

    writer.op(OP_VARIABLE, &[push_pointer, push, STORAGE_PUSH_CONSTANT]);

    let label = writer.id();
    writer.op(OP_FUNCTION, &[void, main, 0, function_type]);
    writer.op(OP_LABEL, &[label]);
    let member = writer.id();
    writer.op(OP_ACCESS_CHAIN, &[push_value_pointer, member, push, zero]);
    let address = writer.id();
    writer.op(OP_LOAD, &[u64_type, address, member]);
    let pointer = writer.id();
    writer.op(OP_CONVERT_U_TO_PTR, &[value_pointer, pointer, address]);
    let value = writer.id();
    writer.op(OP_LOAD, &[u32_type, value, pointer, 2, 4]);
    let sum = writer.id();
    writer.op(OP_IADD, &[u32_type, sum, value, one]);
    writer.op(OP_STORE, &[pointer, sum, 2, 4]);
    writer.op(OP_RETURN, &[]);
    writer.op(OP_FUNCTION_END, &[]);

    SpirvModule {
        words: writer.finish(),
        texture: None,
        required_subgroup_size: None,
        lds_array_bytes: 0,
        uses_subgroup_shuffle: false,
        uses_subgroup_ballot: false,
        uses_subgroup_vote: false,
        uses_subgroup_arithmetic: false,
        bvh_loop_bound: super::BvhLoopBound::Off,
        loop_bound: super::LoopBound::Off,
    }
}
