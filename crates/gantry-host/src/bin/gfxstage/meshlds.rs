//! RFC 0014 S8d, `gfxstage --mesh --lds`: LDS and `s_barrier` in a GFX10 mesh
//! program, translated by `emit_mesh_root` and drawn through
//! `create_mesh_pipeline`.
//!
//! Lane *n* writes its thread index to LDS slot *n*, the group waits and
//! barriers, and lane *n* reads slot *(n + 1) mod G* into its vertex colour:
//!
//! ```text
//!   v_lshlrev_b32 v20, 2, v1 ; ds_write_b32 v20, v1   ; LDS[n] = n
//!   s_waitcnt lgkmcnt(0) ; s_barrier                   ; every write is visible
//!   v_add_nc_u32 v21, 1, v1 ; v_and_b32 v21, G - 1, v21
//!   v_lshlrev_b32 v21, 2, v21 ; ds_read_b32 v5, v21    ; v5 = (n + 1) mod G
//!   s_waitcnt lgkmcnt(0)
//!   v_cvt_f32_u32 v6, v5 ; v_mul_f32 v6, step, v6      ; the red channel
//! ```
//!
//! then the strip of `gfxstage/mesh.rs` exports vertex *n* with that colour, so
//! triangle *t*, whose provoking vertex is *t*, is drawn in the colour of
//! lane *t + 1*: a program that read its own slot, or whose barrier did not
//! order the writes, would draw lane *t*'s colour. Two programs run:
//!
//! - one wave32 of 32 lanes (S8a's strip of six vertices and four triangles,
//!   `G = 32`, an LDS allocation of 128 bytes), seven requests;
//! - two wave64s of 128 lanes (S8b's join form with the allocation request
//!   under `wave_index == c`, the 128-vertex strip, `G = 128`, 512 bytes),
//!   both polarities: lane 63 reads the slot lane 64 of the other wave wrote,
//!   so triangle 63 shows lane 64's colour, which only a barrier of the whole
//!   group can order.
//!
//! The container's LDS allocation is `MeshShape::lds_bytes`. Past the device's
//! `maxMeshSharedMemorySize` the host refuses the pipeline by name
//! (`mesh shared memory`): a one-wave program whose allocation is one dword
//! past the device's limit (still under the translator's 64 KiB cap) is created
//! and refused, and the same program at exactly the limit is drawn. Refusals
//! that need no device are asserted by name before the device is opened.
//!
//! `spirv/tests/mesh.rs` in `gfx10-spv` runs both programs word for word
//! (`the_lds_demo_programs_match_a_model_of_the_rotated_strips`); change both.

use anyhow::{anyhow, ensure, Result};
use gantry_host::context::{validation_errors, Context};
use gantry_host::vkhost::VkHost;
use gantry_host_api::pipeline::{RootParameter, RootSignatureDesc};
use gantry_host_api::{GpuError, HostGpu};
use gfx10_spv::spirv::MeshShape;
use gfx10_spv::ShaderError;

use crate::mesh::{
    bytes, check_draws_by, compile_mesh, compile_pixel, join_prologue, mesh_pipeline, shape,
    small_cases, sop1, strip_words_from, vop2, wide_cases, wide_shape, Strip, M0, SMALL,
    S_CMP_EQ_U32, WIDE,
};

const S_BARRIER: u32 = 0xBF8A_0000;
/// `s_waitcnt lgkmcnt(0)`, the other counters at their maxima.
const S_WAITCNT_LGKM0: u32 = 0xBF8C_C07F;

const fn ds_write_b32(addr: u32, data: u32) -> [u32; 2] {
    [0xD834_0000, addr | data << 8]
}

const fn ds_read_b32(vdst: u32, addr: u32) -> [u32; 2] {
    [0xD8D8_0000, addr | vdst << 24]
}

/// The rotation, from the thread index in `v1`: the value of the next thread,
/// modulo the group (`mask + 1` lanes), lands in `v5`.
fn rotate(mask: u32) -> Vec<u32> {
    let mut w = vec![vop2(26, 20, 130, 1)]; // v_lshlrev_b32 v20, 2, v1
    w.extend(ds_write_b32(20, 1)); // ds_write_b32 v20, v1
    w.extend([
        S_WAITCNT_LGKM0,
        S_BARRIER,
        vop2(37, 21, 129, 1), // v_add_nc_u32 v21, 1, v1
    ]);
    if mask <= 64 {
        w.push(vop2(27, 21, 128 + mask, 21)); // v_and_b32 v21, mask, v21
    } else {
        w.extend([vop2(27, 21, 255, 21), mask]); // v_and_b32 v21, literal, v21
    }
    w.push(vop2(26, 21, 130, 21)); // v_lshlrev_b32 v21, 2, v21
    w.extend(ds_read_b32(5, 21)); // ds_read_b32 v5, v21
    w.push(S_WAITCNT_LGKM0);
    w
}

/// One wave32: the send, the lane index, the rotation, the strip.
fn one_wave_words() -> Vec<u32> {
    let mut prologue = vec![
        sop1(3, M0, 0), // s_mov_b32 m0, s0
        0xBF90_0009,    // s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)
        0xD765_0001,    // v_mbcnt_lo_u32_b32 v1, -1, 0
        0x0001_00C1,
    ];
    prologue.extend(rotate(31));
    strip_words_from(&prologue, &SMALL, 4, 256 + 5)
}

/// Two wave64s in the join form with the send under `wave_index == c`.
fn join_words(c: u32) -> Vec<u32> {
    let mut prologue = join_prologue(S_CMP_EQ_U32, c);
    prologue.extend(rotate(127));
    strip_words_from(&prologue, &WIDE, 4, 256 + 5)
}

fn lds_shape(base: MeshShape, lds_bytes: u32) -> MeshShape {
    MeshShape { lds_bytes, ..base }
}

/// The colour byte triangle `t` shows: the red of lane `(t + 1) mod G`.
fn rotated(strip: &Strip, lanes: u32, t: u32) -> [u8; 4] {
    [strip.red_byte((t + 1) % lanes), 0, 0, 255]
}

fn refused(words: &[u32], s: MeshShape, wave64: bool) -> Result<&'static str> {
    match compile_mesh(words, s, wave64) {
        Err(ShaderError::Unsupported { what, .. }) => Ok(what),
        Err(e) => Err(anyhow!("expected a refusal, got {e}")),
        Ok(_) => Err(anyhow!("expected a refusal, got a module")),
    }
}

/// Refusals that need no device, each by name.
fn check_refusals() -> Result<usize> {
    let one = one_wave_words();
    // A barrier in the block only the sending wave reaches: the other wave
    // would never arrive.
    let mut in_send = join_words(0);
    in_send.splice(6..6, [S_BARRIER]);
    in_send[3] = 0xBF84_0003; // s_cbranch_scc0 over the three-dword send block
    let cases = [
        // An `ds_*` access with no allocation, and one past the console's cap.
        (&one, lds_shape(shape(), 0), false, "lds size"),
        (&one, lds_shape(shape(), 64 * 1024 + 4), false, "lds size"),
        (
            &in_send,
            lds_shape(wide_shape(), 512),
            true,
            "mesh barrier placement",
        ),
    ];
    for (words, s, wave64, want) in cases {
        let got = refused(words, s, wave64)?;
        ensure!(got == want, "refusal {got:?}, expected {want:?}");
    }
    Ok(cases.len())
}

pub fn run(device: Option<usize>, validation: bool) -> Result<()> {
    let refusals = check_refusals()?;
    let one = compile_mesh(&one_wave_words(), lds_shape(shape(), 128), false)?;
    let joins = [
        compile_mesh(&join_words(0), lds_shape(wide_shape(), 512), true)?,
        compile_mesh(&join_words(1), lds_shape(wide_shape(), 512), true)?,
    ];
    for (name, module, want) in [
        ("one wave", &one, 128),
        ("join, wave 0 sends", &joins[0], 512),
        ("join, wave 1 sends", &joins[1], 512),
    ] {
        ensure!(
            module.lds_array_bytes == want,
            "{name}: lds_array_bytes {}, expected {want}",
            module.lds_array_bytes
        );
        ensure!(
            module.required_subgroup_size.is_none(),
            "{name}: a lane-local mesh module asked for subgroup size {:?}",
            module.required_subgroup_size
        );
    }
    let pixel = compile_pixel(3)?;
    if let Ok(dir) = std::env::var("GANTRY_SPV_DIR") {
        std::fs::create_dir_all(&dir)?;
        for (name, module) in [
            ("gfxstage_mesh_lds", &one),
            ("gfxstage_mesh_lds_join0", &joins[0]),
            ("gfxstage_mesh_lds_join1", &joins[1]),
        ] {
            std::fs::write(
                std::path::Path::new(&dir).join(format!("{name}.spv")),
                bytes(&module.words),
            )?;
        }
    }
    let context = Context::new(validation, device, None)?;
    let device_name = context.name.clone();
    let host = VkHost::new(context)?;
    if !HostGpu::features(&host).mesh_shaders {
        println!(
            "device: {device_name} | gfxstage --mesh --lds SKIPPED: the device has no mesh shaders"
        );
        return Ok(());
    }
    // The binding bound is the smaller of the two mesh shared-memory limits:
    // with no task stage the payload-and-shared limit bounds the shared
    // memory alone, and either may be the tighter one.
    let limits = host.mesh_limits();
    let shared_limit = match limits.max_payload_and_shared_memory_size {
        0 => limits.max_shared_memory_size,
        payload => payload.min(limits.max_shared_memory_size),
    };
    let gpu: &dyn HostGpu = &host;
    let params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 3,
    }];
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&params))?;

    // The one-wave program: rotation by one lane over 32 lanes.
    let pipeline = mesh_pipeline(gpu, sig, &one, &pixel)?;
    let small = check_draws_by(gpu, pipeline, &SMALL, &small_cases(), |t| {
        rotated(&SMALL, 32, t)
    })?;
    gpu.wait_idle()?;
    gpu.destroy_graphics_pipeline(pipeline);

    // The join form: lane 63 reads the slot lane 64 wrote.
    let wide = wide_cases();
    let (mut wide_compared, mut wide_summary) = (0, Vec::new());
    for (c, module) in joins.iter().enumerate() {
        let pipeline = mesh_pipeline(gpu, sig, module, &pixel)?;
        let tally = check_draws_by(gpu, pipeline, &WIDE, &wide, |t| rotated(&WIDE, 128, t))?;
        ensure!(
            tally.covered_right > 0,
            "send in wave {c}: no triangle of lanes 64 to 127 was compared"
        );
        wide_compared += tally.compared;
        wide_summary.push(format!(
            "wave {c} sends: {} covered pixels, {} in lanes 64-127's half",
            tally.covered, tally.covered_right
        ));
        gpu.wait_idle()?;
        gpu.destroy_graphics_pipeline(pipeline);
    }

    // The shared-memory budget: the device's own limit is the line. A
    // one-wave program whose allocation is one dword past it is refused by the
    // host, and at the limit it is drawn.
    let mut budget = String::from("the limit is past the translator's 64 KiB cap, not exercised");
    if shared_limit > 0 && shared_limit < 64 * 1024 {
        let over = compile_mesh(
            &one_wave_words(),
            lds_shape(shape(), shared_limit + 4),
            false,
        )?;
        let made = mesh_pipeline(gpu, sig, &over, &pixel);
        ensure!(
            matches!(
                made.as_ref().map_err(|e| e.downcast_ref::<GpuError>()),
                Err(Some(GpuError::Unsupported("mesh shared memory")))
            ),
            "an LDS allocation of {} bytes was not refused as \"mesh shared memory\" (the limit is {shared_limit})",
            shared_limit + 4
        );
        let at = compile_mesh(&one_wave_words(), lds_shape(shape(), shared_limit), false)?;
        let pipeline = mesh_pipeline(gpu, sig, &at, &pixel)?;
        let tally = check_draws_by(gpu, pipeline, &SMALL, &small_cases()[..1], |t| {
            rotated(&SMALL, 32, t)
        })?;
        gpu.wait_idle()?;
        gpu.destroy_graphics_pipeline(pipeline);
        budget = format!(
            "{} bytes refused as \"mesh shared memory\", {shared_limit} bytes (the binding mesh shared-memory limit) drawn: {} pixels equal the reference",
            shared_limit + 4,
            tally.compared
        );
    }

    gpu.destroy_root_signature(sig);
    drop(host);
    let errors = validation_errors();
    ensure!(errors == 0, "{errors} Vulkan validation error(s)");
    println!(
        "device: {device_name} | gfxstage --mesh --lds (RFC 0014 S8d) PASS | one wave32 of 32 lanes, lane n shows lane n+1's colour: {} draws, {} pixels equal the rotated reference (covered pixels per draw: {}) | 128-lane join form, send under wave_index == 0 and == 1, lane 63 reads lane 64's slot: {} draws, {wide_compared} pixels equal the reference ({}) | shared memory: {budget} | {refusals} refusals by name",
        small_cases().len(),
        small.compared,
        small.summary.join(", "),
        2 * wide.len(),
        wide_summary.join("; ")
    );
    Ok(())
}
