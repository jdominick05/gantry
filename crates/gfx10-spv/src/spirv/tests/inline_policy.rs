//! Tests for [`HelperInlinePolicy`], `gantry_bvh_translate_va` exemption, and
//! memory-safety guard preservation across all policies.

use super::root::{global_store, root_interp, s_mov_const, v_mov_const, v_mov_sgpr};
use super::*;
use crate::spirv::{HeapBinding, HeapKind};

fn build_prog(words: &[u32], wave64: bool) -> Program {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    crate::ir::build(&code, wave64, 1).expect("build test program")
}

fn no_io() -> Io {
    Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    }
}

const fn v_mul_legacy_f32(vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (0x07 << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn v_mad_f32(vdst: u32, src0: u32, src1: u32, src2: u32) -> [u32; 2] {
    [
        0xD513_0000 | vdst,
        (src0 & 0x1FF) | ((src1 & 0x1FF) << 9) | ((src2 & 0x1FF) << 18),
    ]
}

const fn buffer_load_dword(
    vdst: u32,
    vaddr: u32,
    srsrc_lo: u32,
    offen: bool,
    offset: u16,
) -> [u32; 2] {
    let w0 = 0xE030_0000 | ((offen as u32) << 12) | ((offset as u32) & 0xFFF);
    let w1 = (0x7D << 24) | ((srsrc_lo >> 2) << 16) | (vdst << 8) | vaddr;
    [w0, w1]
}

const fn buffer_store_dword(
    vdata: u32,
    vaddr: u32,
    srsrc_lo: u32,
    offen: bool,
    offset: u16,
) -> [u32; 2] {
    let w0 = 0xE070_0000 | ((offen as u32) << 12) | ((offset as u32) & 0xFFF);
    let w1 = (0x7D << 24) | ((srsrc_lo >> 2) << 16) | (vdata << 8) | vaddr;
    [w0, w1]
}

const fn mimg_word0_op(opcode: u32, dim: u32, dmask: u32, unorm: bool) -> u32 {
    0xF000_0000 | (opcode << 18) | (dim << 3) | (dmask << 8) | if unorm { 1 << 12 } else { 0 }
}

const fn mimg_word1(vdata: u8, vaddr: u8, rsrc: u8, sampler: u8) -> u32 {
    (vaddr as u32)
        | ((vdata as u32) << 8)
        | (((rsrc as u32) >> 2) << 16)
        | (((sampler as u32) >> 2) << 21)
}

const ALL_POLICIES: [HelperInlinePolicy; 3] = [
    HelperInlinePolicy::DontInlineAll,
    HelperInlinePolicy::InlineEligible,
    HelperInlinePolicy::InlineAll,
];

#[test]
fn helper_inline_policy_matrix() {
    assert_eq!(
        HelperInlinePolicy::default(),
        HelperInlinePolicy::InlineEligible
    );
    assert_eq!(
        EmitOptions::default().helper_inline_policy(),
        HelperInlinePolicy::InlineEligible
    );
    for (policy, class, expected) in [
        (
            HelperInlinePolicy::DontInlineAll,
            HelperClass::SmallBranchless,
            FN_CONTROL_DONT_INLINE,
        ),
        (
            HelperInlinePolicy::DontInlineAll,
            HelperClass::SmallGuarded { sites: 1 },
            FN_CONTROL_DONT_INLINE,
        ),
        (
            HelperInlinePolicy::DontInlineAll,
            HelperClass::Heavy,
            FN_CONTROL_DONT_INLINE,
        ),
        (
            HelperInlinePolicy::DontInlineAll,
            HelperClass::NamedHook,
            FN_CONTROL_DONT_INLINE,
        ),
        (
            HelperInlinePolicy::InlineEligible,
            HelperClass::SmallBranchless,
            FN_CONTROL_NONE,
        ),
        (
            HelperInlinePolicy::InlineEligible,
            HelperClass::SmallGuarded { sites: 0 },
            FN_CONTROL_NONE,
        ),
        (
            HelperInlinePolicy::InlineEligible,
            HelperClass::SmallGuarded { sites: 8 },
            FN_CONTROL_NONE,
        ),
        (
            HelperInlinePolicy::InlineEligible,
            HelperClass::SmallGuarded { sites: 9 },
            FN_CONTROL_DONT_INLINE,
        ),
        (
            HelperInlinePolicy::InlineEligible,
            HelperClass::Heavy,
            FN_CONTROL_DONT_INLINE,
        ),
        (
            HelperInlinePolicy::InlineEligible,
            HelperClass::NamedHook,
            FN_CONTROL_DONT_INLINE,
        ),
        (
            HelperInlinePolicy::InlineAll,
            HelperClass::SmallBranchless,
            FN_CONTROL_NONE,
        ),
        (
            HelperInlinePolicy::InlineAll,
            HelperClass::SmallGuarded { sites: 100 },
            FN_CONTROL_NONE,
        ),
        (
            HelperInlinePolicy::InlineAll,
            HelperClass::Heavy,
            FN_CONTROL_NONE,
        ),
        (
            HelperInlinePolicy::InlineAll,
            HelperClass::NamedHook,
            FN_CONTROL_DONT_INLINE,
        ),
    ] {
        assert_eq!(
            policy.function_control(class),
            expected,
            "policy={policy:?} class={class:?}"
        );
    }
}

#[test]
fn legacy_alu_and_hw_ftz_respect_all_policies_and_default_is_byte_identical() {
    let mut cw = vec![v_mov_sgpr(1, 2), v_mov_sgpr(2, 3)];
    for _ in 0..16u32 {
        cw.push(v_mul_legacy_f32(4, 256 + 1, 2));
        cw.extend(v_mad_f32(4, 256 + 4, 256 + 1, 256 + 2));
    }
    cw.push(v_mov_const(0, 0x80));
    cw.extend(global_store(0, 4, 0, 0));
    cw.push(0xBF81_0000);
    let program = build_prog(&cw, false);

    let default_mod = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("default");
    let explicit_default = emit_compute_with_options(
        &program,
        &no_io(),
        4,
        [1, 1, 1],
        0,
        EmitOptions::default().with_helper_inline_policy(HelperInlinePolicy::InlineEligible),
    )
    .expect("explicit InlineEligible");
    assert_eq!(
        default_mod.words, explicit_default.words,
        "EmitOptions::default() must be byte-identical to InlineEligible"
    );

    for denorm_mode in [F32DenormMode::Software, F32DenormMode::HardwareFtz32] {
        for policy in ALL_POLICIES {
            let opts = EmitOptions::default()
                .with_f32_denorm_mode(denorm_mode)
                .with_helper_inline_policy(policy);
            let m = emit_compute_with_options(&program, &no_io(), 4, [1, 1, 1], 0, opts)
                .expect("emit legacy alu");
            let label = format!("legacy_{denorm_mode:?}_{policy:?}");
            validate_vulkan_spirv(&label, &m.words);
            let (entries, helpers, dont_inline) =
                assert_function_controls_for_policy(&label, &m.words, policy);
            assert_eq!(entries, 1);
            let expected_helpers = match denorm_mode {
                F32DenormMode::Software => 2,      // flush_denormal + legacy_mul
                F32DenormMode::HardwareFtz32 => 1, // legacy_mul only
            };
            assert_eq!(helpers, expected_helpers, "{label}");
            let expected_dont = match policy {
                HelperInlinePolicy::DontInlineAll => expected_helpers,
                HelperInlinePolicy::InlineEligible | HelperInlinePolicy::InlineAll => 0,
            };
            assert_eq!(dont_inline, expected_dont, "{label}");
        }
    }
}

#[test]
fn mubuf_site_density_and_oob_guards_across_policies() {
    let build_mubuf = |count: u32| -> Program {
        let mut cw = vec![v_mov_const(0, 0x80)]; // v0 = 0
        for i in 0..count {
            let off = (i * 4) as u16;
            cw.extend(buffer_load_dword(1, 0, 0, true, off));
            cw.extend(buffer_store_dword(1, 0, 4, true, off));
        }
        cw.push(0xBF81_0000);
        build_prog(&cw, false)
    };

    let low = build_mubuf(2); // 2 loads, 2 stores (<= 8)
    let high = build_mubuf(12); // 12 loads, 12 stores (> 8)

    for (name, prog, expect_eligible_dont) in [
        ("mubuf_low_2", &low, 0usize), // mubuf_bounds + guarded_load + guarded_store all None
        ("mubuf_high_12", &high, 2usize), // mubuf_bounds None, guarded_load + guarded_store DontInline
    ] {
        for policy in ALL_POLICIES {
            let opts = EmitOptions::default().with_helper_inline_policy(policy);
            let m = emit_compute_with_options(prog, &no_io(), 8, [1, 1, 1], 0, opts)
                .expect("emit mubuf");
            let label = format!("{name}_{policy:?}");
            validate_vulkan_spirv(&label, &m.words);
            let (entries, helpers, dont_inline) =
                assert_function_controls_for_policy(&label, &m.words, policy);
            assert_eq!(entries, 1);
            assert_eq!(
                helpers, 3,
                "{label}: mubuf_bounds + guarded_load + guarded_store"
            );
            let expected_dont = match policy {
                HelperInlinePolicy::DontInlineAll => 3,
                HelperInlinePolicy::InlineEligible => expect_eligible_dont,
                HelperInlinePolicy::InlineAll => 0,
            };
            assert_eq!(dont_inline, expected_dont, "{label}");

            // Safety invariant: every policy preserves selection merge + bounds check opcodes.
            let ops = opcodes(&m.words);
            assert!(
                ops.contains(&OP_SELECTION_MERGE),
                "{label}: guarded load/store must retain OpSelectionMerge"
            );
            assert!(
                ops.contains(&OP_U_LESS_THAN_EQUAL),
                "{label}: mubuf_bounds must retain OpULessThanEqual"
            );
        }
    }

    // Functional OOB verification under InlineEligible and InlineAll using root_interp.
    const IN_BASE: u64 = 0x1000;
    const OUT_BASE: u64 = 0x2000;
    for policy in [
        HelperInlinePolicy::InlineEligible,
        HelperInlinePolicy::InlineAll,
    ] {
        let m = emit_compute_with_options(
            &low,
            &no_io(),
            8,
            [1, 1, 1],
            0,
            EmitOptions::default().with_helper_inline_policy(policy),
        )
        .expect("emit low mubuf");
        // Descriptor size = 4 bytes: offset 0 is in bounds, offset 4 is OOB (must read 0 and drop store).
        let mut env = root_interp::Env {
            push: vec![
                IN_BASE as u32,
                (IN_BASE >> 32) as u32,
                4, // num_records = 4 bytes
                0,
                OUT_BASE as u32,
                (OUT_BASE >> 32) as u32,
                4, // num_records = 4 bytes
                0,
            ],
            memory: std::collections::HashMap::from([
                (IN_BASE, 0xCAFE_BABE),
                (IN_BASE + 4, 0xDEAD_BEEF),
                (OUT_BASE, 0x1111_1111),
                (OUT_BASE + 4, 0x2222_2222),
            ]),
            ..Default::default()
        };
        root_interp::run(&m.words, &mut env);
        assert_eq!(env.memory[&OUT_BASE], 0xCAFE_BABE, "{policy:?} in-bounds");
        assert_eq!(
            env.memory[&(OUT_BASE + 4)],
            0x2222_2222,
            "{policy:?} OOB store must be dropped"
        );
    }
}

#[test]
fn lds_and_heap_guards_hold_under_inline_all_and_eligible() {
    // 1. LDS load/store + atomic under all three policies.
    let lds_words = [
        0x7E00_0280u32, // v_mov_b32 v0, 0
        0x7E02_02FF,
        0x0000_1234, // v_mov_b32 v1, 0x1234
        0xD834_0000, // ds_write_b32 v0, v1
        0x0001_0000,
        0xD8D8_0000, // ds_read_b32 v2, v0
        0x0200_0000,
        0xD880_0000, // ds_add_rtn_u32 v3, v0, v1
        0x0300_0100,
        0xBF81_0000, // s_endpgm
    ];
    let lds_prog = build_prog(&lds_words, false);
    for policy in ALL_POLICIES {
        let m = emit_compute_with_options(
            &lds_prog,
            &no_io(),
            0,
            [1, 1, 1],
            16,
            EmitOptions::default().with_helper_inline_policy(policy),
        )
        .expect("emit lds");
        let label = format!("lds_{policy:?}");
        validate_vulkan_spirv(&label, &m.words);
        let (_, helpers, dont_inline) =
            assert_function_controls_for_policy(&label, &m.words, policy);
        assert_eq!(helpers, 3, "{label}: lds_load + lds_store + lds_atomic");
        let expected_dont = match policy {
            HelperInlinePolicy::DontInlineAll => 3,
            HelperInlinePolicy::InlineEligible => 1, // atomic stays DontInline; load/store None
            HelperInlinePolicy::InlineAll => 0,
        };
        assert_eq!(dont_inline, expected_dont, "{label}");
        assert!(opcodes(&m.words).contains(&OP_SELECTION_MERGE));
    }

    // 2. Descriptor-heap `s_load_dwordx16`: high fanout (16 sites > 8) stays DontInline under Eligible.
    let root = RootBlock::layout(
        &[
            RootShape::Heap(HeapKind::Resource),
            RootShape::Constants(1),
            RootShape::Table(1),
        ],
        false,
    )
    .expect("layout");
    let bindings = vec![
        (16, SgprBinding::Constant { field: 1, dword: 0 }),
        (20, SgprBinding::TableLo { field: 2, range: 0 }),
        (21, SgprBinding::TableHi { field: 2, range: 0 }),
        (8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 })),
    ];
    let mut cw = Vec::new();
    cw.push(s_mov_const(9, 128));
    // s_load_dwordx16 s[32:47], s[8:9], null offset:0
    cw.extend([0xF400_0000 | (4 << 18) | (32 << 6) | (8 >> 1), 0xFA00_0000]);
    cw.push(v_mov_const(0, 128));
    for j in 0..16u32 {
        cw.push(v_mov_sgpr(1, 32 + j));
        cw.extend(global_store(0, 1, 20, 4 * j));
    }
    cw.push(0xBF81_0000);
    let heap_prog = build_prog(&cw, false);
    for (policy, expected_dont) in [
        (HelperInlinePolicy::DontInlineAll, 1usize),
        (HelperInlinePolicy::InlineEligible, 1usize), // 16 sites > 8
        (HelperInlinePolicy::InlineAll, 0usize),
    ] {
        let m = emit_compute_root_with(
            &heap_prog,
            &no_io(),
            &root,
            &bindings,
            [1, 1, 1],
            0,
            EmitOptions::default().with_helper_inline_policy(policy),
        )
        .expect("emit heap x16");
        let label = format!("heap_x16_{policy:?}");
        validate_vulkan_spirv(&label, &m.words);
        let (_, helpers, dont_inline) =
            assert_function_controls_for_policy(&label, &m.words, policy);
        assert_eq!(helpers, 1);
        assert_eq!(dont_inline, expected_dont, "{label}");
        assert!(opcodes(&m.words).contains(&OP_SELECTION_MERGE));
    }
}

#[test]
fn bvh_va_hook_stays_dont_inline_under_every_policy() {
    let mut words = vec![
        0xF428_0302u32,
        0xFA00_0000, // s_buffer_load_dwordx4 s[12:15], s[4:7], null
    ];
    for r in 16..=26u32 {
        words.push(v_mov_const(r, 0x80));
    }
    words.extend([
        0xF198_9F01,
        0x0003_0C10, // image_bvh_intersect_ray v[12:15], v[16:26], s[12:15] dmask:0xf unorm r128
        0xBF81_0000, // s_endpgm
    ]);
    let prog = build_prog(&words, false);
    let spec = BvhSpec::rdna2_public_spec();
    for (policy, expected_dont) in [
        (HelperInlinePolicy::DontInlineAll, 3usize), // buffer_load + va_hook + bvh_helper
        (HelperInlinePolicy::InlineEligible, 2usize), // buffer_load None, va_hook + bvh_helper DontInline
        (HelperInlinePolicy::InlineAll, 1usize), // ONLY gantry_bvh_translate_va stays DontInline!
    ] {
        let opts = EmitOptions::default()
            .with_bvh_mode(BvhMode::Software(spec))
            .with_bvh_address_mode(BvhAddressMode::GuestVaHook)
            .with_helper_inline_policy(policy);
        let m = emit_compute_with_options(&prog, &no_io(), 8, [32, 1, 1], 0, opts)
            .expect("emit bvh hook");
        let label = format!("bvh_va_hook_{policy:?}");
        validate_vulkan_spirv(&label, &m.words);
        let (entries, helpers, dont_inline) =
            assert_function_controls_for_policy(&label, &m.words, policy);
        assert_eq!(entries, 1);
        assert_eq!(helpers, 3, "{label}: buffer_load + va_hook + bvh_helper");
        assert_eq!(dont_inline, expected_dont, "{label}");

        // Explicitly double-check gantry_bvh_translate_va by OpName.
        let (_, fns) = function_controls(&label, &m.words);
        let hook = fns
            .iter()
            .find(|(_, _, name)| name.as_deref() == Some("gantry_bvh_translate_va"))
            .expect("gantry_bvh_translate_va must exist");
        assert_eq!(
            hook.1, FN_CONTROL_DONT_INLINE,
            "{label}: gantry_bvh_translate_va MUST remain DontInline under {policy:?}"
        );
    }
}

#[test]
fn heavy_image_sample_stays_dont_inline_under_eligible_and_inlines_under_all() {
    let cw = [
        v_mov_const(0, 0x80),
        v_mov_const(1, 0x80),
        v_mov_const(2, 0x80),
        mimg_word0_op(0x024, 1, 0xF, false), // image_sample_l dim:2D
        mimg_word1(4, 0, 0, 8),
        0xBF81_0000,
    ];
    let prog = build_prog(&cw, false);
    for (policy, expected_dont) in [
        (HelperInlinePolicy::DontInlineAll, 1usize),
        (HelperInlinePolicy::InlineEligible, 1usize), // image sample helper is Heavy
        (HelperInlinePolicy::InlineAll, 0usize),
    ] {
        let m = emit_compute_with_options(
            &prog,
            &no_io(),
            12,
            [1, 1, 1],
            0,
            EmitOptions::default().with_helper_inline_policy(policy),
        )
        .expect("emit sample_l");
        let label = format!("sample_l_{policy:?}");
        validate_vulkan_spirv(&label, &m.words);
        let (entries, helpers, dont_inline) =
            assert_function_controls_for_policy(&label, &m.words, policy);
        assert_eq!(entries, 1);
        assert_eq!(helpers, 1);
        assert_eq!(dont_inline, expected_dont, "{label}");
    }
}
