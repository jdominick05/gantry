//! Generated shaders with enough arithmetic for compile time and size to show.
//! Every constant comes from a seed, so a new seed is a shader the driver has
//! never compiled.

use anyhow::{anyhow, Result};
use std::fmt::Write;

fn body(seed: u64, ops: u32) -> String {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut constant = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        0.001 + (state % 1_000_000) as f64 / 1_000_003.0
    };
    let mut text = String::new();
    for _ in 0..ops {
        let [a, b, c, d, e] = [(); 5].map(|()| constant());
        let _ = writeln!(
            text,
            "  x = x * {a:.9} + sin(y * {b:.9}) * {c:.9};\n  y = y * {d:.9} + sqrt(abs(x) + {e:.9});"
        );
    }
    text
}

fn words(source: &str) -> Result<Vec<u32>> {
    let module =
        naga::front::wgsl::parse_str(source).map_err(|error| anyhow!("wgsl parse: {error}"))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::MESH_SHADER | naga::valid::Capabilities::IMMEDIATES,
    )
    .validate(&module)
    .map_err(|error| anyhow!("wgsl validate: {error:?}"))?;
    let options = naga::back::spv::Options {
        lang_version: (1, 4),
        // Its zero fill adds an invocation-id input beside the shader's own.
        zero_initialize_workgroup_memory: naga::back::spv::ZeroInitializeWorkgroupMemoryMode::None,
        ..Default::default()
    };
    let mut writer =
        naga::back::spv::Writer::new(&options).map_err(|error| anyhow!("spv writer: {error}"))?;
    let mut words = Vec::new();
    writer
        .write(&module, &info, None, &None, &mut words)
        .map_err(|error| anyhow!("spv emit: {error}"))?;
    Ok(words)
}

pub fn compute(seed: u64, ops: u32) -> Result<Vec<u32>> {
    let body = body(seed, ops);
    words(&format!(
        "@group(0) @binding(0) var<storage, read_write> io: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
  var x = io[id.x];
  var y = f32(id.x);
{body}  io[id.x] = x + y;
}}"
    ))
}

/// What a host asks of every stage: the push block of its root signature, which
/// is one `u32` for a signature without parameters, and no descriptor binding.
/// The declaration, and a read that keeps it; both empty for the other arms.
fn root(rooted: bool) -> (&'static str, &'static str) {
    if rooted {
        ("var<immediate> root: u32;\n", "  x = x + f32(root);\n")
    } else {
        ("", "")
    }
}

/// A compute shader for a host.
pub fn compute_alone(seed: u64, ops: u32) -> Result<Vec<u32>> {
    let body = body(seed, ops);
    let (declaration, read) = root(true);
    words(&format!(
        "{declaration}@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) i: u32) {{
  var x = f32(i);
  var y = 0.5;
{read}{body}}}"
    ))
}

const VARYINGS: &str = "struct Out {
  @builtin(position) position: vec4<f32>,
  @location(0) colour: vec4<f32>,
}";

pub fn vertex(seed: u64, ops: u32, rooted: bool) -> Result<Vec<u32>> {
    let body = body(seed, ops);
    let (declaration, read) = root(rooted);
    words(&format!(
        "{VARYINGS}
{declaration}@vertex
fn main(@builtin(vertex_index) i: u32) -> Out {{
  var x = f32(i);
  var y = f32(i * 7u);
{read}{body}  var out: Out;
  out.position = vec4<f32>(x, y, 0.5, 1.0);
  out.colour = vec4<f32>(x, y, x * y, 1.0);
  return out;
}}"
    ))
}

pub fn fragment(seed: u64, ops: u32, rooted: bool) -> Result<Vec<u32>> {
    let body = body(seed, ops);
    let (declaration, read) = root(rooted);
    words(&format!(
        "{declaration}@fragment
fn main(@location(0) colour: vec4<f32>) -> @location(0) vec4<f32> {{
  var x = colour.x;
  var y = colour.y;
{read}{body}  return vec4<f32>(x, y, colour.z, colour.w);
}}"
    ))
}

/// The instructions after the header, each with its opcode.
fn instructions(words: &[u32]) -> impl Iterator<Item = (u32, &[u32])> {
    let mut rest = &words[5..];
    std::iter::from_fn(move || {
        let first = *rest.first()?;
        let (instruction, after) = rest.split_at(((first >> 16) as usize).clamp(1, rest.len()));
        rest = after;
        Some((first & 0xFFFF, instruction))
    })
}

/// `words` without `ArrayStride`, and without `Offset` outside the push block.
/// naga puts them on the types of a mesh shader's Workgroup variable, which
/// Vulkan refuses, and a push block needs them.
fn without_layout_decorations(words: &[u32]) -> Vec<u32> {
    // `OpVariable` in the PushConstant class, then what its `OpTypePointer`
    // points at.
    let pointers: Vec<u32> = instructions(words)
        .filter(|(opcode, operands)| *opcode == 59 && operands.get(3) == Some(&9))
        .filter_map(|(_, operands)| operands.get(1).copied())
        .collect();
    let blocks: Vec<u32> = instructions(words)
        .filter(|(opcode, operands)| {
            *opcode == 32 && operands.get(1).is_some_and(|id| pointers.contains(id))
        })
        .filter_map(|(_, operands)| operands.get(3).copied())
        .collect();
    let mut kept = words[..5].to_vec();
    for (opcode, instruction) in instructions(words) {
        let layout = (opcode == 71 && instruction.get(2) == Some(&6))
            || (opcode == 72
                && instruction.get(3) == Some(&35)
                && !instruction.get(1).is_some_and(|id| blocks.contains(id)));
        if !layout {
            kept.extend_from_slice(instruction);
        }
    }
    kept
}

pub fn mesh(seed: u64, ops: u32, rooted: bool) -> Result<Vec<u32>> {
    let body = body(seed, ops);
    let (declaration, read) = root(rooted);
    // A host pins a mesh stage to a subgroup size only where the workgroup
    // fills whole subgroups.
    let width = if rooted { 64 } else { 1 };
    let module = words(&format!(
        "enable wgpu_mesh_shader;
{VARYINGS}
struct Primitive {{
  @builtin(triangle_indices) indices: vec3<u32>,
}}
struct Meshlet {{
  @builtin(vertices) vertices: array<Out, 3>,
  @builtin(primitives) primitives: array<Primitive, 1>,
  @builtin(vertex_count) vertex_count: u32,
  @builtin(primitive_count) primitive_count: u32,
}}
{declaration}var<workgroup> meshlet: Meshlet;
@mesh(meshlet) @workgroup_size({width})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
  var x = f32(id.x);
  var y = 0.5;
{read}{body}  meshlet.vertex_count = 3u;
  meshlet.primitive_count = 1u;
  meshlet.vertices[0].position = vec4<f32>(x, y, 0.5, 1.0);
  meshlet.vertices[0].colour = vec4<f32>(x, y, 0.0, 1.0);
  meshlet.vertices[1].position = vec4<f32>(y, x, 0.5, 1.0);
  meshlet.vertices[1].colour = vec4<f32>(y, x, 0.0, 1.0);
  meshlet.vertices[2].position = vec4<f32>(x + y, y, 0.5, 1.0);
  meshlet.vertices[2].colour = vec4<f32>(x, 0.0, y, 1.0);
  meshlet.primitives[0].indices = vec3<u32>(0u, 1u, 2u);
}}"
    ))?;
    Ok(without_layout_decorations(&module))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_stage_compiles_and_the_seed_changes_the_words() {
        type Stage = fn(u64, u32) -> Result<Vec<u32>>;
        let stages: [Stage; 8] = [
            compute,
            compute_alone,
            |seed, ops| vertex(seed, ops, false),
            |seed, ops| vertex(seed, ops, true),
            |seed, ops| fragment(seed, ops, false),
            |seed, ops| fragment(seed, ops, true),
            |seed, ops| mesh(seed, ops, false),
            |seed, ops| mesh(seed, ops, true),
        ];
        for stage in stages {
            let first = stage(1, 3).expect("the shader compiles");
            assert_eq!(first[0], 0x0723_0203);
            assert_ne!(first, stage(2, 3).expect("the shader compiles"));
        }
    }
}
