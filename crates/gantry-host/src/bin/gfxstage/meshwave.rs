//! RFC 0014 S8c, `gfxstage --mesh --wave-state`: a GFX10 mesh program whose
//! waves are real, translated by `emit_mesh_root` in wave-state mode and drawn
//! through `create_mesh_pipeline_ex` with the exact subgroup size the module
//! asks for.
//!
//! The program is S8b's 128-lane group (two wave64s, the allocation request
//! under `s_cmp_eq_u32 wave_index, c`, the thread index `wave_index * 64 +
//! lane`, the 128-vertex strip of `gfxstage/mesh.rs`) with one region of EXEC
//! control and a wave-wide read added before the exports:
//!
//! ```text
//!   v_cmp_le_u32 vcc, s7, v1              ; thread index >= T (a root constant)
//!   s_and_saveexec_b64 s[12:13], vcc      ; EXEC narrowed to those lanes
//!   s_cbranch_execz over                  ; a wave with none of them skips
//!   v_readfirstlane_b32 s5, v1            ; the first active lane's thread index
//!   v_mov_b32 v15, s5
//!   s_mov_b64 exec, s[12:13]
//!   v_cvt_f32_u32 v5, v15 ; v_mul_f32 v5, 1/255, v5
//! ```
//!
//! and parameter 0 carries `(red, v5, 0, 1)`. A lane at or above `T` therefore
//! gets `max(T, 64 w)` in its green byte, `w` being its wave: the first active
//! lane of the wave. The values the same program would give if each invocation
//! read its own register (the lane-local lowering) are the thread index
//! itself, so the readback tells the two apart, and `T = 70` takes the EXEC
//! branch in wave 0 and not in wave 1.
//!
//! The mesh stage must run at subgroup size 64 with full subgroups; a device
//! that cannot give it answers `Unsupported("mesh subgroup size")` and the demo
//! prints the `SKIPPED:` line of RFC 0014 section 11 after checking that name.
//! `spirv/tests/mesh.rs` runs the same program shape word for word on an
//! interpreter with real subgroups, in order and reversed, word for word
//! (`the_wave_state_demo_program_matches_a_model_of_the_strip`); change both.

use anyhow::{anyhow, ensure, Result};
use gantry_host::context::{validation_errors, Context};
use gantry_host::vkhost::VkHost;
use gantry_host_api::pipeline::{
    DepthState, MeshPipelineDesc, MeshPipelineDescEx, RasterState, RenderTargetState,
    RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::Format;
use gantry_host_api::{GpuError, HostGpu};
use gfx10_spv::io::{Input, Io};
use gfx10_spv::ir::{build, Reg};
use gfx10_spv::spirv::SpirvModule;
use gfx10_spv::spirv::{emit_mesh_root, MeshOptions, MeshShape, RootBlock, RootShape, SgprBinding};

use crate::f16io::vop1;
use crate::mesh::{
    bytes, compile_pixel, draw, m0, sop1, strip_words_with, vop2, vopc, wide_shape, CLEAR, M0,
    S_CMP_EQ_U32, WIDE,
};

/// The root constant that carries `T`, as a user SGPR.
const THRESHOLD_SGPR: u32 = 7;
const WAVE: u32 = 64;

/// The program: the guard and the send of the join form, the thread index, the
/// EXEC region and the green channel, then the strip with its exports.
fn wave_words(c: u32) -> Vec<u32> {
    let prologue = [
        0x8000_0000 | (0x27 << 23) | (4 << 16) | (255 << 8) | 3, // s_bfe_u32 s4, s3, lit
        0x0004_0018,                                             // bits 27:24
        0xBF00_0000 | (S_CMP_EQ_U32 << 16) | ((128 + c) << 8) | 4, // s_cmp_eq_u32 s4, c
        0xBF84_0002,                                             // s_cbranch_scc0 over the send
        sop1(3, M0, 0),                                          // s_mov_b32 m0, s0
        0xBF90_0009,                                             // s_sendmsg MSG_GS_ALLOC_REQ
        0xD765_0001,                                             // v_mbcnt_lo_u32_b32 v1, -1, 0
        0x0001_00C1,
        0xD766_0001, // v_mbcnt_hi_u32_b32 v1, -1, v1
        (257 << 9) | 193,
        vop1(1, 17, 4),                // v_mov_b32 v17, s4
        vop2(26, 17, 134, 17),         // v_lshlrev_b32 v17, 6, v17
        vop2(37, 1, 256 + 17, 1),      // v_add_nc_u32 v1, v17, v1
        vop1(1, 15, 128),              // v_mov_b32 v15, 0
        vopc(0xC3, THRESHOLD_SGPR, 1), // v_cmp_le_u32 vcc, s7, v1
        sop1(0x24, 12, 106),           // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0002,                   // s_cbranch_execz over the region
        vop1(2, 5, 257),               // v_readfirstlane_b32 s5, v1
        vop1(1, 15, 5),                // v_mov_b32 v15, s5
        sop1(4, 126, 12),              // s_mov_b64 exec, s[12:13]
        vop1(6, 5, 256 + 15),          // v_cvt_f32_u32 v5, v15
        vop2(8, 5, 255, 5),            // v_mul_f32 v5, 1/255, v5
        (1.0f32 / 255.0).to_bits(),
    ];
    strip_words_with(&prologue, &WIDE, 5)
}

fn compile_wave(c: u32, shape: MeshShape) -> Result<SpirvModule> {
    let program = build(&bytes(&wave_words(c)), true, 1)?;
    let mut io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    if let Some(&(_, value)) = program.inputs.iter().find(|(reg, _)| *reg == Reg::S(3)) {
        io.inputs.push((value, Input::MergedWaveInfo));
    }
    let root = RootBlock::layout(&[RootShape::Constants(4)], false)?;
    let binding = |dword| SgprBinding::Constant { field: 0, dword };
    let bindings = [
        (0, binding(0)),
        (1, binding(1)),
        (2, binding(2)),
        (THRESHOLD_SGPR as u8, binding(3)),
    ];
    Ok(emit_mesh_root(
        &program,
        &io,
        &root,
        &bindings,
        shape,
        MeshOptions { flip_y: true },
    )?)
}

/// The green byte of the triangle whose provoking vertex is lane `t` of the
/// group: the first active lane of its wave, or 0 for a lane below `T` or a
/// wave that took the EXEC branch.
fn green(t: u32, threshold: u32) -> u8 {
    if t < threshold {
        return 0;
    }
    let first = threshold.max(t / WAVE * WAVE);
    (f64::from(first as f32 * (1.0f32 / 255.0)) * 255.0).round() as u8
}

struct Case {
    name: &'static str,
    vertices: u32,
    threshold: u32,
}

const CASES: [Case; 6] = [
    Case {
        name: "T 0",
        vertices: 128,
        threshold: 0,
    },
    Case {
        name: "T 16",
        vertices: 128,
        threshold: 16,
    },
    Case {
        name: "T 40",
        vertices: 128,
        threshold: 40,
    },
    Case {
        name: "T 70 (wave 0 branches over)",
        vertices: 128,
        threshold: 70,
    },
    Case {
        name: "T 128 (both branch over)",
        vertices: 128,
        threshold: 128,
    },
    Case {
        name: "T 40 V100",
        vertices: 100,
        threshold: 40,
    },
];

fn pipeline(
    gpu: &dyn HostGpu,
    sig: gantry_host_api::RootSignatureId,
    mesh: &SpirvModule,
    pixel: &SpirvModule,
    size: u32,
) -> Result<gantry_host_api::GraphicsPipelineId, GpuError> {
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let base = MeshPipelineDesc {
        root_signature: sig,
        task: None,
        mesh: ShaderDesc::new(ShaderStage::Mesh, ShaderCode::Spirv(&mesh.words), "main"),
        fragment: ShaderDesc::new(
            ShaderStage::Fragment,
            ShaderCode::Spirv(&pixel.words),
            "main",
        ),
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    };
    gpu.create_mesh_pipeline_ex(&MeshPipelineDescEx::new(base).with_subgroup_size(size))
}

/// Refusals of the wave-state mode that need no device, each by name.
fn check_refusals() -> Result<usize> {
    // 100 lanes of wave64 are not whole waves.
    let odd = MeshShape {
        group_size: 100,
        ..wide_shape()
    };
    match compile_wave(0, odd) {
        Err(e) => match e.downcast_ref::<gfx10_spv::ShaderError>() {
            Some(gfx10_spv::ShaderError::Unsupported { what, .. }) => {
                ensure!(
                    *what == "mesh group size",
                    "refusal {what:?}, expected \"mesh group size\""
                );
            }
            _ => return Err(anyhow!("expected a named refusal, got {e}")),
        },
        Ok(_) => return Err(anyhow!("expected a refusal, got a module")),
    }
    Ok(1)
}

/// The named skip of a device whose subgroup operations do not cover the mesh
/// stage (or the module's dynamic broadcast). The host is already dropped.
fn skip_no_operations(device_name: &str, refusals: usize) -> Result<()> {
    let errors = validation_errors();
    ensure!(errors == 0, "{errors} Vulkan validation error(s)");
    println!(
        "device: {device_name} | gfxstage --mesh --wave-state SKIPPED: mesh wave-state: the device's subgroup operations do not cover the mesh stage (the module needs ballots and a dynamic broadcast there) | {refusals} refusals by name"
    );
    Ok(())
}

pub fn run(device: Option<usize>, validation: bool) -> Result<()> {
    let refusals = check_refusals()?;
    let modules = [
        compile_wave(0, wide_shape())?,
        compile_wave(1, wide_shape())?,
    ];
    for module in &modules {
        ensure!(
            module.required_subgroup_size == Some(WAVE),
            "the wave-state module asks for subgroup size {:?}, expected Some({WAVE})",
            module.required_subgroup_size
        );
    }
    let pixel = compile_pixel(4)?;
    if let Ok(dir) = std::env::var("GANTRY_SPV_DIR") {
        std::fs::create_dir_all(&dir)?;
        for (name, module) in [
            ("gfxstage_mesh_wave0", &modules[0]),
            ("gfxstage_mesh_wave1", &modules[1]),
        ] {
            std::fs::write(
                std::path::Path::new(&dir).join(format!("{name}.spv")),
                bytes(&module.words),
            )?;
        }
    }
    let context = Context::new(validation, device, None)?;
    let device_name = context.name.clone();
    // The ballot of the EXEC branch needs the device's subgroup operations in
    // the mesh stage; `VkHost` does not read them, so the demo does, after the
    // host has had its say on the subgroup size.
    let features = &context.features;
    let ballots_in_mesh = features
        .subgroup_supported_stages
        .contains(ash::vk::ShaderStageFlags::MESH_EXT)
        && features
            .subgroup_supported_operations
            .contains(ash::vk::SubgroupFeatureFlags::BALLOT);
    let host = VkHost::new(context)?;
    if !HostGpu::features(&host).mesh_shaders {
        println!(
            "device: {device_name} | gfxstage --mesh --wave-state SKIPPED: the device has no mesh shaders"
        );
        return Ok(());
    }
    // The pipeline is only built where the mesh stage has the subgroup
    // operations the module uses: `VkHost` answers `Unsupported("subgroup
    // operations")` for the rest (and records a validation error if the check
    // were skipped), so a device the demo knows to lack them skips first.
    if !ballots_in_mesh {
        drop(host);
        return skip_no_operations(&device_name, refusals);
    }
    let gpu: &dyn HostGpu = &host;
    let params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 4,
    }];
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&params))?;
    // A width above the device's maximum is refused by its name, never split.
    let too_wide = pipeline(gpu, sig, &modules[0], &pixel, 2 * WAVE);
    if matches!(too_wide, Err(GpuError::Unsupported("subgroup operations"))) {
        // The device's other subgroup limits (dynamic broadcast) rule the
        // module out before its size is looked at.
        gpu.destroy_root_signature(sig);
        drop(host);
        return skip_no_operations(&device_name, refusals);
    }
    ensure!(
        matches!(too_wide, Err(GpuError::Unsupported("mesh subgroup size"))),
        "subgroup size {} was not refused as \"mesh subgroup size\": {too_wide:?}",
        2 * WAVE
    );
    let refusals = refusals + 1;
    let mut compared = 0;
    let mut summary = Vec::new();
    for (c, module) in modules.iter().enumerate() {
        let made = pipeline(gpu, sig, module, &pixel, WAVE);
        let pipeline = match made {
            Ok(pipeline) => pipeline,
            Err(GpuError::Unsupported("mesh subgroup size")) => {
                gpu.destroy_root_signature(sig);
                drop(host);
                let errors = validation_errors();
                ensure!(errors == 0, "{errors} Vulkan validation error(s)");
                println!(
                    "device: {device_name} | gfxstage --mesh --wave-state SKIPPED: mesh wave-state: the device cannot give the mesh stage subgroup size {WAVE} (create_mesh_pipeline_ex answered Unsupported(\"mesh subgroup size\")) | {refusals} refusals by name"
                );
                return Ok(());
            }
            Err(GpuError::Unsupported("subgroup operations")) => {
                gpu.destroy_root_signature(sig);
                drop(host);
                return skip_no_operations(&device_name, refusals);
            }
            Err(e) => return Err(e.into()),
        };
        for case in &CASES {
            let constants = [m0(case.vertices, 128), u32::MAX, u32::MAX, case.threshold];
            let got = draw(gpu, pipeline, &WIDE, &constants)?;
            let drawn: Vec<u32> = (0..WIDE.triangles)
                .filter(|&t| t + 2 < case.vertices)
                .collect();
            let want = WIDE.reference_by(&drawn, |t| {
                [WIDE.red_byte(t), green(t, case.threshold), 0, 255]
            });
            let mut covered = 0;
            let mut green_covered = 0;
            for (i, want) in want.iter().enumerate() {
                let Some(want) = want else { continue };
                let have: [u8; 4] = got[i * 4..i * 4 + 4].try_into()?;
                ensure!(
                    have == *want,
                    "send in wave {c}, {}: pixel ({}, {}) is {have:?}, expected {want:?}",
                    case.name,
                    i as u32 % WIDE.width,
                    i as u32 / WIDE.width
                );
                compared += 1;
                covered += usize::from(*want != CLEAR);
                green_covered += usize::from(want[1] != 0);
            }
            ensure!(
                covered > 0,
                "send in wave {c}, {}: nothing covered",
                case.name
            );
            // A case in which some lane reads a first active lane must show it.
            ensure!(
                case.threshold >= 128 || green_covered > 0,
                "send in wave {c}, {}: no pixel carries a first-active-lane value",
                case.name
            );
            if c == 0 {
                summary.push(format!("{} {covered}/{green_covered}", case.name));
            }
        }
        gpu.wait_idle()?;
        gpu.destroy_graphics_pipeline(pipeline);
    }
    gpu.destroy_root_signature(sig);
    drop(host);
    let errors = validation_errors();
    ensure!(errors == 0, "{errors} Vulkan validation error(s)");
    println!(
        "device: {device_name} | gfxstage --mesh --wave-state (RFC 0014 S8c) PASS | two wave64s at required subgroup size {WAVE} with full subgroups, send under wave_index == 0 and == 1: {} draws, {compared} pixels equal the reference with a first-active-lane read under a narrowed EXEC and an EXEC branch (covered/green-carrying pixels per draw: {}), {refusals} refusals by name",
        2 * CASES.len(),
        summary.join(", ")
    );
    Ok(())
}
