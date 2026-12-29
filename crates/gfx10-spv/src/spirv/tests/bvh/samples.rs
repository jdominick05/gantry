//! Ray sample telemetry: identity of the existing modes, emission, recording
//! behavior in the interpreter and the decoder.

use super::*;
use crate::ShaderError;
use crate::spirv::HelperInlinePolicy;
use crate::spirv::bvh_samples::{self as layout, DecodeError, RaySample, flag, header_word, word};

/// The single-instruction shader with lane 0 removed from EXEC around the
/// intersection, and its `v0` thread id input.
fn masked_bvh_shader() -> (Program, Io) {
    let mut words = Vec::new();
    for i in 0..11u32 {
        words.push(0x7E00_0200 | ((1 + i) << 17) | (8 + i));
    }
    words.extend([
        0xBE94_037E, // s_mov_b32 s20, exec_lo
        0x7DAA_0080, // v_cmpx_ne_u32 0, v0
    ]);
    words.extend(mimg_bvh(BVH_OP, 16, 1, 4, false));
    words.extend([
        0xBEFE_0314, // s_mov_b32 exec_lo, s20
        0xBF81_0000, // s_endpgm
    ]);
    let program = build(&words);
    let io = tid_io(&program);
    (program, io)
}

fn fnv1a64(words: &[u32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in words.iter().flat_map(|word| word.to_le_bytes()) {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Digests of the `Off` and `CountersAt` modules. Ray sampling left them as
/// they were; the null node guard added ten words to each.
#[test]
fn off_and_counters_modules_are_unchanged_by_ray_sampling() {
    let spec = BvhSpec::rdna2_public_spec();
    let (root, bindings) = build_telemetry_root();
    let counters = BvhTelemetry::CountersAt {
        field: 1,
        lo_dword: 0,
    };
    let (masked, masked_io) = masked_bvh_shader();
    let variants: [(&str, Program, Io, u32, EmitOptions); 6] = [
        (
            "w32",
            build_single_bvh_shader(false, false, false, false),
            no_io(),
            32,
            software_options(spec),
        ),
        (
            "w64",
            build_single_bvh_shader(false, false, false, true),
            no_io(),
            64,
            software_options(spec),
        ),
        (
            "wide_a16_nsa",
            build_single_bvh_shader(true, true, true, false),
            no_io(),
            32,
            software_options(spec),
        ),
        (
            "va_hook",
            build_single_bvh_shader(false, false, false, false),
            no_io(),
            32,
            software_options(spec).with_bvh_address_mode(BvhAddressMode::GuestVaHook),
        ),
        (
            "native",
            build_single_bvh_shader(false, false, false, false),
            no_io(),
            32,
            software_options(spec).with_bvh_float_mode(BvhFloatMode::NativeFloatPreserve),
        ),
        ("masked", masked, masked_io, 32, software_options(spec)),
    ];
    let mut actual = Vec::new();
    for (name, program, io, lanes, options) in variants {
        for (mode, telemetry) in [("off", BvhTelemetry::Off), ("counters", counters)] {
            let module = emit_compute_root_with(
                &program,
                &io,
                &root,
                &bindings,
                [lanes, 1, 1],
                0,
                options.clone().with_bvh_telemetry(telemetry),
            )
            .expect("emit identity variant");
            actual.push((
                format!("{name}/{mode}"),
                module.words.len(),
                fnv1a64(&module.words),
            ));
        }
    }
    let expected: [(usize, u64); 12] = [
        (0x4763, 0x146a_31b9_013c_5cfe),
        (0x48b2, 0xc942_ae25_edd4_e115),
        (0x4763, 0xbf96_9ba5_ccb6_7717),
        (0x48b2, 0x1653_e80b_cdf9_6391),
        (0x4a1a, 0x94b6_6ed7_a9f6_8ef7),
        (0x4b69, 0x9073_30cb_747b_9f05),
        (0x47e0, 0xa980_bfef_772a_be83),
        (0x4947, 0xa2d7_3c0a_4bb2_912d),
        (0x1b79, 0x586a_86da_c8ed_a8ab),
        (0x1cc8, 0x71b9_8d03_19da_91da),
        (0x46fa, 0x54c8_703a_f043_1816),
        (0x4849, 0x629e_2463_774d_67e8),
    ];
    let got: Vec<(usize, u64)> = actual.iter().map(|a| (a.1, a.2)).collect();
    assert_eq!(got, expected, "{actual:#x?}");
}

const TELEM: u64 = 0x0000_0004_0000_0000;
const OUT: u64 = 0x0000_0003_0000_0000;
const BASE: u64 = 0x0000_0001_0000_0000;
const OFFSET: u32 = 64;
const REGION: u64 = TELEM + OFFSET as u64;
const TAG: u32 = 0xC0DE_0001;

fn sampling() -> BvhTelemetry {
    BvhTelemetry::CountersAndRaySamplesAt {
        field: 1,
        lo_dword: 0,
        sample_offset: OFFSET,
        shader_tag: TAG,
    }
}

fn counters() -> BvhTelemetry {
    BvhTelemetry::CountersAt {
        field: 1,
        lo_dword: 0,
    }
}

fn emit_with(program: &Program, io: &Io, lanes: u32, options: EmitOptions) -> SpirvModule {
    let (root, bindings) = build_telemetry_root();
    emit_compute_root_with(program, io, &root, &bindings, [lanes, 1, 1], 0, options)
        .expect("emit sampling module")
}

fn emit_single(telemetry: BvhTelemetry) -> SpirvModule {
    emit_with(
        &build_single_bvh_shader(false, false, false, false),
        &no_io(),
        32,
        software_options(BvhSpec::rdna2_public_spec()).with_bvh_telemetry(telemetry),
    )
}

const STRIDE: u64 = REGION + 4 * header_word::STRIDE as u64;
const ASKED: u64 = REGION + 4 * header_word::ASKED as u64;
const ONLY: u64 = REGION + 4 * header_word::ONLY as u64;

fn arm(mem: &mut BTreeMap<u64, u32>, generation: u32, rays: u32) {
    arm_stride(mem, generation, rays, 0);
}

fn arm_stride(mem: &mut BTreeMap<u64, u32>, generation: u32, rays: u32, stride: u32) {
    let header = layout::header(generation, rays, stride).expect("valid generation");
    for (i, word) in header.into_iter().enumerate() {
        mem.insert(REGION + 4 * i as u64, word);
    }
}

fn asked(mem: &BTreeMap<u64, u32>) -> u32 {
    layout::asked_count(&region_bytes(mem)).expect("whole region")
}

/// Run invocations `0..count` in order, each with a ray that names it.
fn invoke_numbered(words: &[u32], mem: &mut BTreeMap<u64, u32>, scene: &Scene, count: u32) {
    for i in 0..count {
        let extent = 100.0 + i as f32;
        let ray = TestRay::from_f32(extent, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]);
        invoke(words, mem, TELEM, scene.tri, ray, scene.tsharp);
    }
}

/// Which invocations of [`invoke_numbered`] the records of `generation` hold,
/// in slot order.
fn recorded(mem: &BTreeMap<u64, u32>, generation: u32) -> Vec<u32> {
    decoded(mem, generation)
        .iter()
        .map(|ray| {
            assert!(ray.torn.is_empty(), "torn: {ray:?}");
            ray.steps[0].extent as u32 - 100
        })
        .collect()
}

struct Invocation {
    result: [u32; 4],
    phys_loads: Vec<u64>,
    atomic_loads: Vec<u64>,
}

/// One invocation of a single-site module against shared `mem`.
fn invoke(
    words: &[u32],
    mem: &mut BTreeMap<u64, u32>,
    telem: u64,
    ptr: u64,
    ray: TestRay,
    tsharp: [u32; 4],
) -> Invocation {
    let mut push = pack_bvh_push(OUT, tsharp, ptr, ray, false, false);
    push.resize(19, 0);
    push.extend([telem as u32, (telem >> 32) as u32]);
    let mut env = Env::new(push, [0, 0, 0], std::mem::take(mem));
    run_spirv(words, &mut env);
    let result = std::array::from_fn(|i| env.memory[&(OUT + 4 * i as u64)]);
    *mem = env.memory;
    Invocation {
        result,
        phys_loads: env.phys_loads,
        atomic_loads: env.atomic_loads,
    }
}

fn region_bytes(mem: &BTreeMap<u64, u32>) -> Vec<u8> {
    (0..u64::from(layout::REGION_BYTES / 4))
        .flat_map(|i| {
            mem.get(&(REGION + 4 * i))
                .copied()
                .unwrap_or(0)
                .to_le_bytes()
        })
        .collect()
}

fn decoded(mem: &BTreeMap<u64, u32>, generation: u32) -> Vec<RaySample> {
    layout::decode(&region_bytes(mem), generation).expect("decode region")
}

/// Words present where records go.
fn record_words(mem: &BTreeMap<u64, u32>) -> usize {
    mem.range(REGION + u64::from(layout::HEADER_BYTES)..TELEM + 0x1000_0000)
        .count()
}

struct Scene {
    mem: BTreeMap<u64, u32>,
    box16: u64,
    box32: u64,
    tri: u64,
    tsharp: [u32; 4],
}

fn scene() -> Scene {
    let mut mem = BTreeMap::new();
    let box16 = write_box16(
        &mut mem,
        BASE,
        0,
        [0x105, u32::MAX, 0x205, u32::MAX],
        [f16_aabb([0.0, 0.0, 1.0], [1.0, 1.0, 2.0]); 4],
    );
    let box32 = write_box32(
        &mut mem,
        BASE,
        2,
        [0x100, u32::MAX, 0x200, 0x300],
        [f32_aabb([-1.0, -1.0, 1.0], [2.0, 2.0, 5.0]); 4],
    );
    let tri = write_tri_node(
        &mut mem,
        BASE,
        4,
        [
            [0.0, 0.0, 2.0],
            [2.0, 0.0, 2.0],
            [0.0, 2.0, 2.0],
            [2.0, 2.0, 2.0],
            [0.0, 0.0, 0.0],
        ],
        0x42,
    )[0];
    Scene {
        mem,
        box16,
        box32,
        tri,
        tsharp: make_bvh_tsharp(BASE, 15, 0, true, 8),
    }
}

fn ray() -> TestRay {
    TestRay::from_f32(10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0])
}

fn opcode_count(words: &[u32], target: u32) -> usize {
    let mut at = 5;
    let mut count = 0;
    while at < words.len() {
        count += usize::from(words[at] & 0xFFFF == target);
        at += (words[at] >> 16).max(1) as usize;
    }
    count
}

#[test]
fn ray_sample_modules_validate_and_add_one_loop_free_function() {
    let spec = BvhSpec::rdna2_public_spec();
    let base = software_options(spec);
    let (masked, masked_io) = masked_bvh_shader();
    let variants = [
        (
            "w32",
            build_single_bvh_shader(false, false, false, false),
            no_io(),
            32,
            base.clone(),
        ),
        (
            "w64",
            build_single_bvh_shader(false, false, false, true),
            no_io(),
            64,
            base.clone(),
        ),
        (
            "wide_a16",
            build_single_bvh_shader(true, true, true, false),
            no_io(),
            32,
            base.clone(),
        ),
        (
            "va_hook",
            build_single_bvh_shader(false, false, false, false),
            no_io(),
            32,
            base.clone()
                .with_bvh_address_mode(BvhAddressMode::GuestVaHook),
        ),
        (
            "native",
            build_single_bvh_shader(false, false, false, false),
            no_io(),
            32,
            base.clone()
                .with_bvh_float_mode(BvhFloatMode::NativeFloatPreserve),
        ),
        ("masked", masked, masked_io, 32, base.clone()),
        (
            "inline_all",
            build_single_bvh_shader(false, false, false, false),
            no_io(),
            32,
            base.with_helper_inline_policy(HelperInlinePolicy::InlineAll),
        ),
    ];
    for (name, program, io, lanes, options) in variants {
        let with_counters = emit_with(
            &program,
            &io,
            lanes,
            options.clone().with_bvh_telemetry(counters()),
        );
        let module = emit_with(&program, &io, lanes, options.with_bvh_telemetry(sampling()));
        validate_vulkan_spirv(&format!("bvh_ray_samples_{name}"), &module.words);
        // OpLoopMerge, OpFunction, OpAtomicLoad.
        assert_eq!(
            opcode_count(&module.words, 246),
            opcode_count(&with_counters.words, 246),
            "{name}: sampling adds no loop"
        );
        assert_eq!(
            opcode_count(&module.words, 54),
            opcode_count(&with_counters.words, 54) + 1,
            "{name}: one recorder"
        );
        // The arm word, then the stride and the only tag once armed.
        assert_eq!(opcode_count(&module.words, 227), 3, "{name}: header loads");
    }
}

#[test]
fn ray_sample_modules_validate_in_every_stage() {
    let options = software_options(BvhSpec::rdna2_public_spec()).with_bvh_telemetry(sampling());
    let root =
        RootBlock::layout(&[RootShape::Descriptor, RootShape::Constants(2)], false).expect("root");
    let bindings: Vec<(u8, SgprBinding)> = (0..4)
        .map(|d| (d as u8, SgprBinding::Descriptor { field: 0, dword: d }))
        .collect();
    let mut base = Vec::new();
    init_tsharp_s4_to_7(&mut base, [0x1000, 0, 3, 0x8000_0000]);
    init_vgprs_zero(&mut base, 1, 11);
    base.extend(mimg_bvh(BVH_OP, 12, 1, 4, false));

    let mut vertex = base.clone();
    vertex.extend([0xF800_08CF, 0x0F0E_0D0C, 0xBF81_0000]);
    let module = emit_vertex_root_with_options(
        &build(&vertex),
        &no_io(),
        &root,
        &bindings,
        VertexOptions::default(),
        &ParamWidths::default(),
        options.clone(),
    )
    .expect("vertex ray samples");
    validate_vulkan_spirv("bvh_ray_samples_vertex", &module.words);

    let mut fragment = base.clone();
    fragment.extend([0xF800_080F, 0x0F0E_0D0C, 0xBF81_0000]);
    let module = emit_fragment_root_with_options(
        &build(&fragment),
        &no_io(),
        &root,
        &bindings,
        &ParamWidths::default(),
        options.clone(),
    )
    .expect("fragment ray samples");
    validate_vulkan_spirv("bvh_ray_samples_fragment", &module.words);

    let mut mesh = vec![0xBE80_0380 | (124 << 16), 0xBF90_0009];
    mesh.extend_from_slice(&base);
    mesh.push(0xBF81_0000);
    let shape = MeshShape {
        group_size: 32,
        max_vertices: 3,
        max_primitives: 1,
        topology: MeshTopology::Triangles,
        lds_bytes: 0,
    };
    let module = emit_mesh_root_with_options(
        &build(&mesh),
        &no_io(),
        &root,
        &bindings,
        shape,
        MeshOptions::default(),
        &ParamWidths::default(),
        options,
    )
    .expect("mesh ray samples");
    validate_vulkan_spirv("bvh_ray_samples_mesh", &module.words);
}

#[test]
fn ray_sample_mode_rejects_bad_config_and_leaves_other_shaders_alone() {
    let spec = BvhSpec::rdna2_public_spec();
    let (root, bindings) = build_telemetry_root();
    let program = build_single_bvh_shader(false, false, false, false);
    let at = |field: u32, sample_offset: u32| BvhTelemetry::CountersAndRaySamplesAt {
        field,
        lo_dword: 0,
        sample_offset,
        shader_tag: 0,
    };
    let largest = (u32::MAX - layout::REGION_BYTES) / 4 * 4;
    for good in [at(1, 64), at(1, 68), at(1, largest)] {
        emit_single(good);
    }
    for bad in [
        at(1, 0),
        at(1, 60),
        at(1, 66),
        at(1, largest + 4),
        at(9, 64),
    ] {
        let error = emit_compute_root_with(
            &program,
            &no_io(),
            &root,
            &bindings,
            [32, 1, 1],
            0,
            software_options(spec).with_bvh_telemetry(bad),
        )
        .expect_err("bad sample config");
        assert!(
            matches!(
                error,
                ShaderError::Unsupported {
                    what: "bvh telemetry",
                    ..
                }
            ),
            "{bad:?}: {error:?}"
        );
    }
    let error = emit_compute_with_options(
        &program,
        &no_io(),
        32,
        [32, 1, 1],
        0,
        software_options(spec).with_bvh_telemetry(sampling()),
    )
    .expect_err("legacy push mode has no root field");
    assert!(matches!(
        error,
        ShaderError::Unsupported {
            what: "bvh telemetry",
            ..
        }
    ));

    let plain = build(&[0x7E00_0281, 0xBF81_0000]);
    let emit_plain = |options: EmitOptions| {
        emit_compute_with_options(&plain, &no_io(), 0, [1, 1, 1], 0, options)
            .expect("plain")
            .words
    };
    assert_eq!(
        emit_plain(EmitOptions::default()),
        emit_plain(software_options(spec).with_bvh_telemetry(at(99, 0)))
    );
    let stub = emit_with(&program, &no_io(), 32, stub_options());
    let stub_sampling = emit_with(
        &program,
        &no_io(),
        32,
        stub_options().with_bvh_telemetry(at(99, 0)),
    );
    assert_eq!(stub.words, stub_sampling.words);
}

#[test]
fn unarmed_and_null_address_record_nothing_and_read_no_extra_memory() {
    let scene = scene();
    let off = emit_single(BvhTelemetry::Off);
    let with_counters = emit_single(counters());
    let sampled = emit_single(sampling());
    for ptr in [scene.box16, scene.box32, scene.tri, 6] {
        let mut mem = scene.mem.clone();
        let plain = invoke(&off.words, &mut mem, TELEM, ptr, ray(), scene.tsharp);
        let counted = invoke(
            &with_counters.words,
            &mut mem,
            TELEM,
            ptr,
            ray(),
            scene.tsharp,
        );

        // A zero arm word, or one without a generation.
        for arm_word in [None, Some(5)] {
            let mut mem = scene.mem.clone();
            if let Some(word) = arm_word {
                mem.insert(REGION, word);
            }
            let run = invoke(&sampled.words, &mut mem, TELEM, ptr, ray(), scene.tsharp);
            assert_eq!(run.result, plain.result);
            assert_eq!(run.phys_loads, counted.phys_loads);
            assert_eq!(run.atomic_loads, [REGION]);
            assert_eq!(record_words(&mem), 0);
            assert_eq!(mem.get(&REGION).copied(), arm_word);
        }

        let mut mem = scene.mem.clone();
        arm(&mut mem, 1, 16);
        let run = invoke(&sampled.words, &mut mem, 0, ptr, ray(), scene.tsharp);
        assert_eq!(run.result, plain.result);
        assert_eq!(run.phys_loads, plain.phys_loads);
        assert!(run.atomic_loads.is_empty());
        assert_eq!(record_words(&mem), 0);
        assert_eq!(Some(mem[&REGION]), layout::arm_word(1, 16));
        assert_eq!(asked(&mem), 0);
    }
}

#[test]
fn records_describe_box_triangle_and_rejected_nodes() {
    let spec = BvhSpec::rdna2_public_spec();
    let scene = scene();
    let off = emit_single(BvhTelemetry::Off);
    let sampled = emit_single(sampling());
    let site = build_single_bvh_shader(false, false, false, false)
        .blocks
        .iter()
        .flat_map(|block| &block.insts)
        .find(|inst| inst.name() == "image_bvh_intersect_ray")
        .expect("intersect")
        .machine
        .offset as u32;
    let bad_type = make_bvh_tsharp(BASE, 15, 0, true, 4);
    let out_of_size = (20u64 << 3) | 5;
    let guards =
        flag::DESCRIPTOR_TYPE_OK | flag::NODE_TYPE_KNOWN | flag::IN_SIZE | flag::IN_ADDRESS_RANGE;
    let read = guards | flag::NODE_VALID | flag::NODE_READ;
    let cases = [
        ("box16", scene.box16, scene.tsharp, read, BASE),
        ("box32", scene.box32, scene.tsharp, read, BASE + 128),
        ("tri", scene.tri, scene.tsharp, read, BASE + 256),
        (
            "instance",
            6,
            scene.tsharp,
            guards & !flag::NODE_TYPE_KNOWN,
            BASE,
        ),
        (
            "type7",
            7,
            scene.tsharp,
            guards & !flag::NODE_TYPE_KNOWN,
            BASE,
        ),
        (
            "bad_type",
            scene.tri,
            bad_type,
            guards & !flag::DESCRIPTOR_TYPE_OK,
            BASE + 256,
        ),
        (
            "oob",
            out_of_size,
            scene.tsharp,
            guards & !flag::IN_SIZE,
            BASE + 20 * 64,
        ),
    ];
    for (name, ptr, tsharp, flags, guest) in cases {
        let mut mem = scene.mem.clone();
        let plain = invoke(&off.words, &mut mem, TELEM, ptr, ray(), tsharp);
        arm(&mut mem, 7, 1);
        let run = invoke(&sampled.words, &mut mem, TELEM, ptr, ray(), tsharp);
        assert_eq!(run.result, plain.result, "{name}: same result when armed");
        let rays = decoded(&mem, 7);
        assert_eq!(rays.len(), 1, "{name}");
        assert_eq!(rays[0].ray, 0, "{name}");
        assert!(rays[0].torn.is_empty(), "{name}");
        let [step] = rays[0].steps[..] else {
            panic!("{name}: one step, got {:?}", rays[0].steps);
        };
        assert_eq!(
            (step.step, step.shader_tag, step.site),
            (0, TAG, site),
            "{name}"
        );
        assert_eq!(step.flags, flags, "{name}");
        assert_eq!(step.node_type, ptr as u32 & 7, "{name}");
        assert_eq!(step.node_pointer, ptr, "{name}");
        assert_eq!(step.descriptor, tsharp, "{name}");
        assert_eq!((step.base_address(), step.size()), (BASE, 15), "{name}");
        assert_eq!(step.guest_address, guest, "{name}");
        assert_eq!(step.extent, 10.0, "{name}");
        assert_eq!(step.origin, [0.5, 0.5, 0.0], "{name}");
        assert_eq!(step.direction, [0.0, 0.0, 1.0], "{name}");
        assert_eq!(
            step.inverse_direction,
            [f32::INFINITY, f32::INFINITY, 1.0],
            "{name}"
        );
        assert_eq!(step.result, plain.result, "{name}");
        if flags & flag::NODE_READ != 0 {
            assert_eq!(step.resolved_address, Some(guest), "{name}");
            // Only the box32 node is read past the smallest node size.
            let kept = if name == "box32" { 32 } else { 16 };
            let words: [u32; layout::NODE_WORDS] = std::array::from_fn(|i| {
                if i < kept {
                    scene.mem.get(&(guest + 4 * i as u64)).copied().unwrap_or(0)
                } else {
                    0
                }
            });
            assert_eq!(step.node_words, Some(words), "{name}");
        } else {
            assert_eq!(step.resolved_address, None, "{name}");
            assert_eq!(step.node_words, None, "{name}");
            // A rejected node is not read, armed or not.
            assert!(run.phys_loads.is_empty(), "{name}: {:X?}", run.phys_loads);
        }
    }
    assert_eq!(spec.box16_size, Some(64), "node words cover a whole box16");
    assert_eq!(spec.box_size, Some(128), "and a whole box32");
}

#[test]
fn inactive_lanes_claim_and_record_nothing() {
    let scene = scene();
    let (program, io) = masked_bvh_shader();
    let module = emit_with(
        &program,
        &io,
        32,
        software_options(BvhSpec::rdna2_public_spec()).with_bvh_telemetry(sampling()),
    );
    for (lane, expected_rays) in [(0, 0), (1, 1)] {
        let mut mem = scene.mem.clone();
        arm(&mut mem, 2, 16);
        let mut push = pack_bvh_push(OUT, scene.tsharp, scene.tri, ray(), false, false);
        push.resize(19, 0);
        push.extend([TELEM as u32, (TELEM >> 32) as u32]);
        let mut env = Env::new(push, [lane, 0, 0], mem);
        run_spirv(&module.words, &mut env);
        assert_eq!(decoded(&env.memory, 2).len(), expected_rays, "lane {lane}");
        // An active lane reads the arm word, the stride and the tag; an
        // inactive one reads none and is not counted.
        assert_eq!(env.atomic_loads.len(), 3 * expected_rays, "lane {lane}");
        assert_eq!(env.memory[&REGION] & 0xFFFFF, expected_rays as u32);
        assert_eq!(asked(&env.memory), expected_rays as u32);
    }
}

#[test]
fn ray_slots_are_bounded_and_rearming_needs_no_clear() {
    let scene = scene();
    let module = emit_single(sampling());
    let mut mem = scene.mem.clone();
    arm(&mut mem, 1, layout::MAX_RAYS + 5);
    for _ in 0..layout::MAX_RAYS + 3 {
        invoke(
            &module.words,
            &mut mem,
            TELEM,
            scene.box32,
            ray(),
            scene.tsharp,
        );
    }
    let rays = decoded(&mem, 1);
    assert_eq!(rays.len(), layout::MAX_RAYS as usize);
    assert!(rays.iter().all(|r| r.steps.len() == 1 && r.torn.is_empty()));
    // The count stops at the limit, so it never reaches the generation, while
    // the asked count goes on.
    assert_eq!(mem[&REGION], 1 << 20 | layout::MAX_RAYS);
    assert_eq!(asked(&mem), layout::MAX_RAYS + 3);
    assert!(
        mem.range(REGION + u64::from(layout::REGION_BYTES)..TELEM + 0x1000_0000)
            .next()
            .is_none()
    );

    // Two rays under a new generation; the records are not cleared.
    arm(&mut mem, 2, 2);
    for _ in 0..4 {
        invoke(
            &module.words,
            &mut mem,
            TELEM,
            scene.tri,
            ray(),
            scene.tsharp,
        );
    }
    let rays = decoded(&mem, 2);
    assert_eq!(rays.iter().map(|r| r.ray).collect::<Vec<_>>(), [0, 1]);
    assert_eq!(asked(&mem), 4, "arming clears the count");
    assert!(rays.iter().all(|r| r.steps[0].node_pointer == scene.tri));
    // Slots the new generation did not take still hold generation 1.
    assert_eq!(decoded(&mem, 1).len(), 14);
    assert!(decoded(&mem, 3).is_empty());

    // A changed word makes the record torn, not wrong.
    let at = layout::record_offset(0, 0).expect("in range");
    *mem.get_mut(&(REGION + u64::from(at) + 4 * word::ORIGIN as u64))
        .expect("recorded origin") ^= 1;
    let rays = decoded(&mem, 2);
    assert!(rays[0].steps.is_empty());
    assert_eq!(rays[0].torn, [0]);
    assert_eq!(rays[1].steps.len(), 1);
}

/// `count` intersections of the same operands in one invocation.
fn repeated_intersections(count: usize) -> Program {
    let mut words = Vec::new();
    for i in 0..11u32 {
        words.push(0x7E00_0200 | ((1 + i) << 17) | (8 + i));
    }
    for _ in 0..count {
        words.extend(mimg_bvh(BVH_OP, 16, 1, 4, false));
    }
    words.push(0x7E00_0280 | (36 << 17)); // v_mov_b32 v36, 0
    global_store_x4(&mut words, 36, 16);
    words.push(0xBF81_0000);
    build(&words)
}

#[test]
fn one_invocation_keeps_its_slot_and_stops_at_the_step_limit() {
    let scene = scene();
    let count = layout::MAX_STEPS as usize + 2;
    let program = repeated_intersections(count);
    let module = emit_with(
        &program,
        &no_io(),
        32,
        software_options(BvhSpec::rdna2_public_spec()).with_bvh_telemetry(sampling()),
    );
    let mut mem = scene.mem.clone();
    arm(&mut mem, 4, 16);
    let run = invoke(
        &module.words,
        &mut mem,
        TELEM,
        scene.tri,
        ray(),
        scene.tsharp,
    );
    assert_eq!(
        run.atomic_loads,
        [REGION, STRIDE, ONLY],
        "one decision per invocation"
    );
    assert_eq!(asked(&mem), 1);
    assert_eq!(mem[&REGION] & 0xFFFFF, 1, "one slot per invocation");
    let rays = decoded(&mem, 4);
    assert_eq!(rays.len(), 1);
    // The first claim of 16 takes the last slot.
    assert_eq!(rays[0].ray, layout::MAX_RAYS - 1);
    let steps: Vec<u32> = rays[0].steps.iter().map(|s| s.step).collect();
    assert_eq!(steps, (0..layout::MAX_STEPS).collect::<Vec<_>>());
    // Each call site has its own offset.
    assert!(rays[0].steps.windows(2).all(|w| w[0].site < w[1].site));
    let past_ray = REGION + u64::from(layout::REGION_BYTES);
    assert!(mem.range(past_ray..TELEM + 0x1000_0000).next().is_none());
}

#[test]
fn a_stack_walk_loop_is_followed_from_the_root() {
    let spec = BvhSpec::rdna2_public_spec();
    let program = build(&build_bvh_walk_words());
    let root = RootBlock::layout(
        &[
            RootShape::Descriptor,
            RootShape::Descriptor,
            RootShape::Descriptor,
            RootShape::Constants(2),
        ],
        false,
    )
    .expect("root");
    let bindings: Vec<(u8, SgprBinding)> = (0..12u32)
        .map(|d| {
            (
                d as u8,
                SgprBinding::Descriptor {
                    field: (d / 4) as usize,
                    dword: d % 4,
                },
            )
        })
        .collect();
    let emit = |telemetry: BvhTelemetry| {
        emit_compute_root_with(
            &program,
            &tid_io(&program),
            &root,
            &bindings,
            [64, 1, 1],
            0,
            software_options(spec).with_bvh_telemetry(telemetry),
        )
        .expect("emit walk")
    };
    let off = emit(BvhTelemetry::Off);
    let sampled = emit(BvhTelemetry::CountersAndRaySamplesAt {
        field: 3,
        lo_dword: 0,
        sample_offset: OFFSET,
        shader_tag: TAG,
    });
    validate_vulkan_spirv("bvh_ray_samples_walk", &sampled.words);

    let (tsharp_at, rays_at) = (0x0000_0002_0000_0000u64, 0x0000_0005_0000_0000u64);
    let push = vec![
        OUT as u32,
        (OUT >> 32) as u32,
        1024,
        0,
        tsharp_at as u32,
        (tsharp_at >> 32) as u32,
        16,
        0,
        rays_at as u32,
        (rays_at >> 32) as u32,
        4096,
        0,
        TELEM as u32,
        (TELEM >> 32) as u32,
    ];
    // A root box whose first child is the root again never drains the stack;
    // the shader's own iteration cap ends it.
    for (cyclic, expected_steps) in [(false, 2), (true, 21)] {
        let mut mem = BTreeMap::new();
        let tri = write_tri_node(
            &mut mem,
            BASE,
            4,
            [
                [0.0, 0.0, 2.0],
                [2.0, 0.0, 2.0],
                [0.0, 2.0, 2.0],
                [0.0; 3],
                [0.0; 3],
            ],
            0x09,
        )[0] as u32;
        let root_ptr = 5u32;
        let first = if cyclic { root_ptr } else { tri };
        write_box32(
            &mut mem,
            BASE,
            0,
            [first, u32::MAX, u32::MAX, u32::MAX],
            [f32_aabb([0.0, 0.0, 1.0], [2.0, 2.0, 3.0]); 4],
        );
        for (i, w) in make_bvh_tsharp(BASE, 15, 0, true, 8)
            .into_iter()
            .enumerate()
        {
            mem.insert(tsharp_at + 4 * i as u64, w);
        }
        let r = ray();
        let ray_words = [root_ptr, r.extent]
            .into_iter()
            .chain(r.orig)
            .chain(r.dir)
            .chain(r.inv);
        for (i, w) in ray_words.enumerate() {
            mem.insert(rays_at + 4 * i as u64, w);
        }
        let run = |module: &SpirvModule, mem: BTreeMap<u64, u32>| {
            let mut env = Env::new(push.clone(), [0, 0, 0], mem);
            run_spirv(&module.words, &mut env);
            let out: [u32; 4] = std::array::from_fn(|i| env.memory[&(OUT + 4 * i as u64)]);
            (out, env.memory)
        };
        let (plain, _) = run(&off, mem.clone());
        arm(&mut mem, 9, 16);
        let (result, mem) = run(&sampled, mem);
        assert_eq!(result, plain, "cyclic={cyclic}");
        let rays = decoded(&mem, 9);
        assert_eq!(rays.len(), 1, "cyclic={cyclic}");
        assert_eq!(rays[0].steps.len(), expected_steps, "cyclic={cyclic}");
        assert_eq!(rays[0].steps[0].node_pointer, u64::from(root_ptr));
        assert_eq!(
            rays[0].steps[1].node_pointer,
            u64::from(first),
            "cyclic={cyclic}"
        );
    }
}

#[test]
fn guest_address_hook_records_both_sides_of_translation() {
    let spec = BvhSpec::rdna2_public_spec();
    let scene = scene();
    let program = build_single_bvh_shader(false, false, false, false);
    let module = emit_with(
        &program,
        &no_io(),
        32,
        software_options(spec)
            .with_bvh_address_mode(BvhAddressMode::GuestVaHook)
            .with_bvh_telemetry(sampling()),
    );
    // The guest names addresses 16 MiB above where the nodes are.
    let guest_base = BASE + 0x0100_0000;
    let rebased = rewrite_va_hook_rebase(&module.words, guest_base, 16 * 64, BASE);
    let tsharp = make_bvh_tsharp(guest_base, 15, 0, true, 8);
    let mut mem = scene.mem.clone();
    arm(&mut mem, 1, 16);
    invoke(&rebased, &mut mem, TELEM, scene.tri, ray(), tsharp);
    // A descriptor outside the hook's window is refused.
    invoke(&rebased, &mut mem, TELEM, scene.tri, ray(), scene.tsharp);
    // Claims count down from the last slot.
    let rays = decoded(&mem, 1);
    let step = rays[1].steps[0];
    assert_eq!(step.guest_address, guest_base + 256);
    assert_eq!(step.resolved_address, Some(BASE + 256));
    assert_eq!(step.node_words.expect("read")[2], 2.0f32.to_bits());
    assert_ne!(step.flags & flag::ADDRESS_HOOK, 0);
    let refused = rays[0].steps[0];
    assert_eq!(refused.guest_address, BASE + 256);
    assert_eq!(refused.resolved_address, None);
    assert_ne!(refused.flags & flag::NODE_VALID, 0);
    assert_eq!(refused.flags & flag::NODE_READ, 0);
    assert_eq!(refused.result, [u32::MAX; 4]);
}

#[test]
fn a_stride_records_every_nth_invocation_to_ask() {
    let scene = scene();
    let module = emit_single(sampling());
    let first = |n: u32| (0..n).collect::<Vec<u32>>();
    // (stride, rays armed, invocations, recorded invocations)
    let cases = [
        (0, 16, 40, first(16)),
        (1, 16, 40, first(16)),
        (2, 4, 40, vec![0, 2, 4, 6]),
        (4, 16, 100, (0..16).map(|i| 4 * i).collect()),
        (30, 16, 100, vec![0, 30, 60, 90]),
        (1000, 16, 100, vec![0]),
        (u32::MAX, 16, 100, vec![0]),
        (3, 0, 10, Vec::new()),
    ];
    for (stride, rays, count, expected) in cases {
        let mut mem = scene.mem.clone();
        arm_stride(&mut mem, 1, rays, stride);
        invoke_numbered(&module.words, &mut mem, &scene, count);
        let mut got = recorded(&mem, 1);
        got.sort_unstable();
        assert_eq!(got, expected, "stride {stride}, rays {rays}");
        assert_eq!(asked(&mem), count, "stride {stride}, rays {rays}");
        assert_eq!(mem[&STRIDE], stride, "the shader only reads the stride");
        assert_eq!(mem[&ONLY], 0, "the shader only reads the tag");
    }
}

#[test]
fn an_only_tag_records_and_counts_that_shader_alone() {
    let scene = scene();
    let module = emit_single(sampling());
    let mut mem = scene.mem.clone();

    // Another shader's tag: nothing is counted and no slot is taken.
    arm(&mut mem, 1, 16);
    mem.insert(ONLY, TAG + 1);
    invoke_numbered(&module.words, &mut mem, &scene, 8);
    assert_eq!(asked(&mem), 0);
    assert_eq!(recorded(&mem, 1), Vec::<u32>::new());
    assert_eq!(mem[&REGION] & 0xFFFFF, 0, "every slot is still free");

    // The invocations of the named shader take the numbers and the slots.
    arm_stride(&mut mem, 2, 16, 3);
    mem.insert(ONLY, TAG);
    invoke_numbered(&module.words, &mut mem, &scene, 8);
    let mut got = recorded(&mem, 2);
    got.sort_unstable();
    assert_eq!(got, [0, 3, 6]);
    assert_eq!(asked(&mem), 8);

    // Arming with a whole header selects every shader again.
    arm(&mut mem, 3, 16);
    assert_eq!(mem[&ONLY], 0);
    invoke_numbered(&module.words, &mut mem, &scene, 2);
    assert_eq!(recorded(&mem, 3).len(), 2);
    assert_eq!(asked(&mem), 2);
}

#[test]
fn rearming_with_a_stride_restarts_the_count() {
    let scene = scene();
    let module = emit_single(sampling());
    let mut mem = scene.mem.clone();
    arm_stride(&mut mem, 1, 16, 3);
    invoke_numbered(&module.words, &mut mem, &scene, 20);
    assert_eq!(recorded(&mem, 1).len(), 7);
    assert_eq!(asked(&mem), 20);

    arm_stride(&mut mem, 2, 16, 5);
    invoke_numbered(&module.words, &mut mem, &scene, 12);
    let mut got = recorded(&mem, 2);
    got.sort_unstable();
    assert_eq!(got, [0, 5, 10]);
    assert_eq!(asked(&mem), 12);
    // Slots the second arming did not take keep the first one's records.
    assert_eq!(recorded(&mem, 1).len(), 4);

    // Disarmed, nothing is counted any more.
    mem.insert(REGION, 0);
    invoke_numbered(&module.words, &mut mem, &scene, 5);
    assert_eq!(asked(&mem), 12);
}

#[test]
fn the_asked_count_and_the_generation_wrap() {
    let scene = scene();
    let module = emit_single(sampling());
    let mut mem = scene.mem.clone();
    arm_stride(&mut mem, layout::MAX_GENERATION, 16, 4);
    mem.insert(ASKED, u32::MAX - 1);
    // Numbers MAX-1, MAX, 0, 1, 2, 3, 4: 0 and 4 are on the stride.
    invoke_numbered(&module.words, &mut mem, &scene, 7);
    let mut got = recorded(&mem, layout::MAX_GENERATION);
    got.sort_unstable();
    assert_eq!(got, [2, 6]);
    assert_eq!(asked(&mem), 5);

    arm_stride(&mut mem, 1, 16, 4);
    invoke_numbered(&module.words, &mut mem, &scene, 1);
    assert_eq!(recorded(&mem, 1), [0]);
}

#[test]
fn a_half_written_header_cannot_move_a_record_to_another_generation() {
    let scene = scene();
    let module = emit_single(sampling());
    let claim = |mem: BTreeMap<u64, u32>, store_before_add: (u64, Vec<(u64, u32)>)| {
        let mut push = pack_bvh_push(OUT, scene.tsharp, scene.tri, ray(), false, false);
        push.resize(19, 0);
        push.extend([TELEM as u32, (TELEM >> 32) as u32]);
        let mut env = Env::new(push, [0, 0, 0], mem);
        env.store_before_add = Some(store_before_add);
        run_spirv(&module.words, &mut env);
        assert!(env.store_before_add.is_none(), "the add ran");
        env.memory
    };
    let next = layout::arm_word(6, 16).expect("valid generation");

    // A re-arm between reading the arm word and claiming: the slot would
    // belong to generation 6 while the stride was generation 5's.
    let mut mem = scene.mem.clone();
    arm(&mut mem, 5, 16);
    let mem = claim(mem, (ASKED, vec![(REGION, next)]));
    assert!(decoded(&mem, 5).is_empty());
    assert!(decoded(&mem, 6).is_empty());
    assert_eq!(record_words(&mem), 0);

    // A disarm at the same point.
    let mut mem = scene.mem.clone();
    arm(&mut mem, 5, 16);
    let mem = claim(mem, (REGION, vec![(REGION, 0)]));
    assert!(decoded(&mem, 5).is_empty());

    // The arm word ahead of the rest: an old stride and count only change
    // which invocations are picked.
    for (stride, count, expected) in [(7, 14, 1), (7, 15, 0), (u32::MAX, 3, 0)] {
        let mut mem = scene.mem.clone();
        mem.extend([(REGION, next), (STRIDE, stride), (ASKED, count)]);
        invoke(
            &module.words,
            &mut mem,
            TELEM,
            scene.tri,
            ray(),
            scene.tsharp,
        );
        let rays = decoded(&mem, 6);
        assert_eq!(rays.len(), expected, "stride {stride}, count {count}");
        assert!(
            rays.iter()
                .all(|r| r.ray < layout::MAX_RAYS && r.torn.is_empty())
        );
    }
}

#[test]
fn decoder_and_arm_word_bounds() {
    assert_eq!(layout::arm_word(0, 16), None);
    assert_eq!(layout::arm_word(layout::MAX_GENERATION + 1, 16), None);
    assert_eq!(layout::arm_word(1, 16), Some(1 << 20));
    assert_eq!(layout::arm_word(1, 99), Some(1 << 20));
    assert_eq!(layout::arm_word(2, 4), Some((2 << 20) | 12));
    assert_eq!(
        layout::arm_word(layout::MAX_GENERATION, 0),
        Some(0xFFF0_0010)
    );
    assert_eq!(layout::header(0, 16, 4), None);
    assert_eq!(layout::header(2, 4, 9), Some([(2 << 20) | 12, 9, 0, 0]));
    let mut head = [0u8; 16];
    head[8..12].copy_from_slice(&77u32.to_le_bytes());
    assert_eq!(layout::asked_count(&head), Ok(77));
    assert_eq!(
        layout::asked_count(&head[..15]),
        Err(DecodeError::TooShort { bytes: 15 })
    );
    assert_eq!(layout::record_offset(0, 0), Some(16));
    assert_eq!(layout::record_offset(1, 1), Some(16 + 33 * 256));
    assert_eq!(layout::record_offset(layout::MAX_RAYS, 0), None);
    assert_eq!(layout::record_offset(0, layout::MAX_STEPS), None);
    assert_eq!(
        layout::record_offset(15, 31).map(|o| o + layout::RECORD_BYTES),
        Some(layout::REGION_BYTES)
    );

    let mut region = vec![0u8; layout::REGION_BYTES as usize];
    assert_eq!(
        layout::decode(&region, 0),
        Err(DecodeError::BadGeneration(0))
    );
    assert_eq!(
        layout::decode(&region[1..], 1),
        Err(DecodeError::TooShort {
            bytes: region.len() - 1
        })
    );
    assert_eq!(layout::decode(&region, 1), Ok(Vec::new()));

    // A record is complete only when its checksum and position agree.
    let mut record = [0u32; layout::RECORD_DWORDS];
    record[word::GENERATION] = 1;
    record[word::RAY] = 2;
    record[word::STEP] = 3;
    record[word::CHECKSUM] = layout::record_checksum(&record);
    let at = layout::record_offset(2, 3).expect("in range") as usize;
    let moved = layout::record_offset(2, 4).expect("in range") as usize;
    for offset in [at, moved] {
        for (i, w) in record.iter().enumerate() {
            region[offset + 4 * i..offset + 4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
    }
    let rays = layout::decode(&region, 1).expect("decode");
    assert_eq!(rays.len(), 1);
    assert_eq!(rays[0].steps.len(), 1);
    assert_eq!(rays[0].steps[0].resolved_address, None);
    assert_eq!(rays[0].torn, [4]);
}
