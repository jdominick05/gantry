//! #471 Slice B: per-dword mixed-width parameter rows (`ParamWidths::with_half_row_masks`,
//! `ParamWidths::pack_row_masks`, `row_channel_layout`) across Vertex, Mesh, and Fragment.
//!
//! Every test asserts interpreter values against the format oracle (`half_export::widen`
//! and IEEE-754 RNE single-rounding) or refusals by exact `ShaderError::Unsupported { what, .. }`.
//! Demo shader word lists match `gantry-host/src/bin/gfxstage/f16split.rs` word for word.

use super::emit_stage::row_channel_layout;
use super::half_export::widen;
use super::half_interp::{p1ll, p2h};
use super::*;
use crate::io::{Barycentric, Input, Io};

const S_ENDPGM: u32 = 0xBF81_0000;

fn exp_inst(target: u32, en: u32, v: [u32; 4], compr: bool, done: bool) -> [u32; 2] {
    let w0 = 0xF800_0000 | (u32::from(done) << 11) | (u32::from(compr) << 10) | (target << 4) | en;
    [w0, (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0]]
}

fn prog_exp(exports: &[[u32; 2]]) -> Vec<u32> {
    let mut w = Vec::new();
    for e in exports {
        w.extend(e);
    }
    w.push(S_ENDPGM);
    w
}

fn mesh_prog_exp(prefix: &[u32], exports: &[[u32; 2]]) -> Vec<u32> {
    let mut w = prefix.to_vec();
    for e in exports {
        w.extend(e);
    }
    w.push(S_ENDPGM);
    w
}

const fn vintrp(op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32) -> u32 {
    0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0
}

fn halves(dword: u32) -> [u32; 2] {
    [widen(dword & 0xFFFF), widen(dword >> 16)]
}

fn refusal<T>(result: Result<T, ShaderError>) -> &'static str {
    match result {
        Err(ShaderError::Unsupported { what, .. }) => what,
        Err(e) => panic!("expected refusal, got {e}"),
        Ok(_) => panic!("expected refusal, got Ok"),
    }
}

fn vertex_program(words: &[u32]) -> (Program, Io) {
    let program = build(words, false);
    let inputs = (0..4u8)
        .filter_map(|c| {
            let (_, value) = program.inputs.iter().find(|(r, _)| *r == Reg::V(c))?;
            Some((*value, Input::Attribute { row: 0, channel: c }))
        })
        .collect();
    let io = Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    (program, io)
}

fn vertex_emit(words: &[u32], widths: &ParamWidths) -> Result<SpirvModule, ShaderError> {
    let (program, io) = vertex_program(words);
    let root = RootBlock::layout(&[], false).expect("empty root");
    emit_vertex_root_with(&program, &io, &root, &[], VertexOptions::default(), widths)
}

fn bary_io(program: &Program) -> Io {
    let mut inputs = Vec::new();
    for (reg, index) in [(0u8, 0u8), (1, 1)] {
        if let Some((_, value)) = program.inputs.iter().find(|(r, _)| *r == Reg::V(reg)) {
            inputs.push((
                *value,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index,
                },
            ));
        }
    }
    Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    }
}

fn fragment_emit(words: &[u32], widths: &ParamWidths) -> Result<SpirvModule, ShaderError> {
    let program = build(words, false);
    let io = bary_io(&program);
    let root = RootBlock::layout(&[], false).expect("empty root");
    emit_fragment_root_with(&program, &io, &root, &[], widths)
}

fn mesh_shape(group_size: u32, max_vertices: u32, max_primitives: u32) -> MeshShape {
    MeshShape {
        group_size,
        max_vertices,
        max_primitives,
        topology: MeshTopology::Triangles,
        lds_bytes: 0,
    }
}

fn mesh_emit(
    words: &[u32],
    shape: MeshShape,
    options: MeshOptions,
    widths: &ParamWidths,
) -> Result<SpirvModule, ShaderError> {
    let program = build(words, false);
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Constants(1)], false).expect("root");
    emit_mesh_root_with(
        &program,
        &io,
        &root,
        &[(0, SgprBinding::Constant { field: 0, dword: 0 })],
        shape,
        options,
        widths,
    )
}

#[test]
fn all_16_half_masks_pack_non_straddling_and_execute_end_to_end() {
    assert_eq!(row_channel_layout(0b0000), [(0, 0), (0, 1), (0, 2), (0, 3)]);
    assert_eq!(row_channel_layout(0b1111), [(0, 0), (0, 2), (1, 0), (1, 2)]);

    let dwords = [0x7BFF_0001u32, 0x03FF_FBFF, 0xBC00_3C00, 0x4000_3555];
    let f32s = [
        0.25f32.to_bits(),
        (-1.5f32).to_bits(),
        3.5f32.to_bits(),
        42.0f32.to_bits(),
    ];

    for mask in 0..=0xFu8 {
        let layout = row_channel_layout(mask);
        let mut occupied = std::collections::BTreeSet::new();
        for c in 0..4usize {
            let (slot, base) = layout[c];
            let width = if (mask >> c) & 1 != 0 { 2 } else { 1 };
            assert!(slot <= 1, "mask {mask:#06b} chan {c} slot {slot}");
            assert!(
                base + width <= 4,
                "mask {mask:#06b} chan {c} straddles: base {base}, width {width}"
            );
            for k in base..base + width {
                assert!(
                    occupied.insert((slot, k)),
                    "mask {mask:#06b} overlaps at ({slot}, {k})"
                );
            }
        }

        let widths = ParamWidths::pack_row_masks([(0, mask, 0xF)]).expect("pack");
        assert_eq!(widths.half_mask(0), mask);
        assert_eq!(widths.is_half(0), mask != 0);
        check_param_link(&widths, &widths, &[0]).expect("link");

        // Build VS exporting row 0 with `EN=0xF` (halves for set bits, f32 for clear bits).
        let mut vs_words = Vec::new();
        let mut vs_in = [0u32; 4];
        for c in 0..4usize {
            if (mask >> c) & 1 != 0 {
                vs_in[c] = dwords[c];
            } else {
                vs_in[c] = f32s[c];
            }
        }
        vs_words.extend(exp_inst(32, 0xF, [0, 1, 2, 3], false, false));
        vs_words.extend(exp_inst(12, 0xF, [0, 1, 2, 3], false, true));
        vs_words.push(S_ENDPGM);
        let vs_mod = vertex_emit(&vs_words, &widths).expect("vs");
        dump_module(&format!("vs_mixed_mask_{mask:02x}"), &vs_mod.words);

        let mut vs_mem = std::collections::BTreeMap::new();
        let vs_out = eval_spirv_stage(&vs_mod.words, &[], &mut vs_mem, &[(30, 0, vs_in)]);

        let mut want_slots = [[0u32; 4]; 2];
        for c in 0..4usize {
            let (slot, base) = layout[c];
            let s = usize::from(slot);
            let b = usize::from(base);
            if (mask >> c) & 1 != 0 {
                let h = halves(dwords[c]);
                want_slots[s][b] = h[0];
                want_slots[s][b + 1] = h[1];
            } else {
                want_slots[s][b] = vs_in[c];
            }
        }
        assert_eq!(
            vs_out[&(30, 0)][..],
            want_slots[0][..],
            "mask {mask:#x} loc 0"
        );
        let needs_slot1 = layout.iter().any(|&(s, _)| s == 1);
        if needs_slot1 {
            assert_eq!(
                vs_out[&(30, 1)][..],
                want_slots[1][..],
                "mask {mask:#x} loc 1"
            );
        } else {
            assert_eq!(widths.split_location(0), None);
        }

        // Build MS exporting row 0 with `EN=0xF`.
        let mut ms_words = vec![sop1(3, 124, 0), 0xBF90_0009];
        for c in 0..4usize {
            ms_words.extend([vop1(1, 2 + c as u32, 255), vs_in[c]]);
        }
        ms_words.extend(exp_inst(12, 0xF, [2, 3, 4, 5], false, false));
        ms_words.extend(exp_inst(32, 0xF, [2, 3, 4, 5], false, true));
        ms_words.push(S_ENDPGM);
        let ms_mod = mesh_emit(
            &ms_words,
            mesh_shape(4, 4, 2),
            MeshOptions::default(),
            &widths,
        )
        .expect("ms");
        dump_module(&format!("ms_mixed_mask_{mask:02x}"), &ms_mod.words);
        let mut ms_mem = std::collections::BTreeMap::new();
        let ms_out = eval_spirv_stage_wave(&ms_mod.words, &[4 | (2 << 12)], 4, &mut ms_mem, &[]);
        assert_eq!(
            ms_out[&(30, 0)][..4],
            want_slots[0][..],
            "ms mask {mask:#x} loc 0"
        );
        if needs_slot1 {
            assert_eq!(
                ms_out[&(30, 1)][..4],
                want_slots[1][..],
                "ms mask {mask:#x} loc 1"
            );
        }

        // Build FS reading all 4 channels (f16 pairs for set bits, f32 pairs for clear bits).
        let mut fs_words = Vec::new();
        let mut half_regs = Vec::new();
        let mut f32_regs = Vec::new();
        for c in 0..4u32 {
            if (mask >> c) & 1 != 0 {
                let r = 3 + c * 2;
                let t = r + 1;
                fs_words.extend(p1ll(r, 0, c, 0, 0));
                fs_words.extend(p2h(r, 0, c, 0, 1, r, false));
                fs_words.extend(p1ll(t, 0, c, 1, 0));
                fs_words.extend(p2h(r, 0, c, 1, 1, t, true));
                half_regs.push((c, r));
            } else {
                let r = 12 + c;
                fs_words.push(vintrp(0, r, 0, c, 0));
                fs_words.push(vintrp(1, r, 0, c, 1));
                f32_regs.push((c, r));
            }
        }
        let mut mrt = 0u32;
        for &(_, r) in &half_regs {
            fs_words.extend(exp_inst(mrt, 0x3, [r, r, 0, 0], true, false));
            mrt += 1;
        }
        for &(_, r) in &f32_regs {
            fs_words.extend(exp_inst(mrt, 0x1, [r, 0, 0, 0], false, false));
            mrt += 1;
        }
        fs_words.push(S_ENDPGM);
        let fs_mod = fragment_emit(&fs_words, &widths).expect("fs");
        dump_module(&format!("fs_mixed_mask_{mask:02x}"), &fs_mod.words);

        let mut fs_inputs = vec![(30, 0, want_slots[0])];
        if needs_slot1 {
            fs_inputs.push((30, 1, want_slots[1]));
        }
        let mut fs_mem = std::collections::BTreeMap::new();
        let fs_out = eval_spirv_stage(&fs_mod.words, &[], &mut fs_mem, &fs_inputs);
        let mut out_idx = 0u32;
        for &(c, _) in &half_regs {
            let want = halves(vs_in[c as usize]);
            assert_eq!(
                fs_out[&(30, out_idx)][..2],
                want,
                "fs mask {mask:#x} half chan {c}"
            );
            out_idx += 1;
        }
        for &(c, _) in &f32_regs {
            assert_eq!(
                fs_out[&(30, out_idx)][0],
                vs_in[c as usize],
                "fs mask {mask:#x} f32 chan {c}"
            );
            out_idx += 1;
        }
    }
}

#[test]
fn one_location_mixed_rows_fit_without_split_and_preserve_all_four_scalars() {
    // Masks 0b0001, 0b0010, 0b0100, and 0b1000 with used_dwords_mask = 0x7 all fit in 1 Location!
    let halves_dw = 0x7BFF_0001u32;
    let f32_a = 3.5f32.to_bits();
    let f32_b = (-12.25f32).to_bits();

    for mask in [0b0001u8, 0b0010, 0b0100] {
        let widths = ParamWidths::pack_row_masks([(0, mask, 0x7)]).expect("1-loc pack");
        assert_eq!(widths.primary_location(0), 0);
        assert_eq!(widths.split_location(0), None);
        assert!(!widths.is_split_half(0));

        // Also test un-packed default primary location with `with_half_row_masks`.
        let direct = ParamWidths::default().with_half_row_masks([(0, mask)]);

        for (tag, w) in [("pack", &widths), ("direct", &direct)] {
            let mut vs_words = Vec::new();
            let mut in_dwords = [0u32; 4];
            let mut f32_vals = [f32_a, f32_b].into_iter();
            for c in 0..3usize {
                in_dwords[c] = if (mask >> c) & 1 != 0 {
                    halves_dw
                } else {
                    f32_vals.next().unwrap()
                };
            }
            vs_words.extend(exp_inst(32, 0x7, [0, 1, 2, 0], false, false));
            vs_words.extend(exp_inst(12, 0xF, [0, 1, 2, 3], false, true));
            vs_words.push(S_ENDPGM);

            let vs_mod = vertex_emit(&vs_words, w).expect("1-loc vs");
            dump_module(&format!("vs_1loc_mask_{mask:02x}_{tag}"), &vs_mod.words);
            let mut vs_mem = std::collections::BTreeMap::new();
            let vs_out = eval_spirv_stage(&vs_mod.words, &[], &mut vs_mem, &[(30, 0, in_dwords)]);
            let loc0: [u32; 4] = vs_out[&(30, 0)].clone().try_into().unwrap();
            assert!(
                !vs_out.contains_key(&(30, 1)),
                "must not declare Location 1"
            );

            // Fragment reads the single-Location mixed row.
            let mut fs_words = Vec::new();
            let mut mrt_vals = [0u32; 4];
            let mut h_reg = 3u32;
            let mut f_reg = 6u32;
            let mut f_slots = Vec::new();
            let mut h_slot = 0u32;
            for c in 0..3u32 {
                if (mask >> c) & 1 != 0 {
                    fs_words.extend(p1ll(h_reg, 0, c, 0, 0));
                    fs_words.extend(p2h(h_reg, 0, c, 0, 1, h_reg, false));
                    fs_words.extend(p1ll(h_reg + 1, 0, c, 1, 0));
                    fs_words.extend(p2h(h_reg, 0, c, 1, 1, h_reg + 1, true));
                    h_slot = h_reg;
                    h_reg += 2;
                } else {
                    fs_words.push(vintrp(0, f_reg, 0, c, 0));
                    fs_words.push(vintrp(1, f_reg, 0, c, 1));
                    f_slots.push(f_reg);
                    f_reg += 1;
                }
            }
            mrt_vals[0] = f_slots[0];
            mrt_vals[1] = f_slots[1];
            fs_words.extend(exp_inst(0, 0x3, [h_slot, h_slot, 0, 0], true, false));
            fs_words.extend(exp_inst(
                1,
                0x3,
                [mrt_vals[0], mrt_vals[1], 0, 0],
                false,
                true,
            ));
            fs_words.push(S_ENDPGM);

            let fs_mod = fragment_emit(&fs_words, w).expect("1-loc fs");
            dump_module(&format!("fs_1loc_mask_{mask:02x}_{tag}"), &fs_mod.words);
            let mut fs_mem = std::collections::BTreeMap::new();
            let fs_out = eval_spirv_stage(&fs_mod.words, &[], &mut fs_mem, &[(30, 0, loc0)]);
            assert_eq!(fs_out[&(30, 0)][..2], halves(halves_dw));
            assert_eq!(fs_out[&(30, 1)][..2], [f32_a, f32_b]);
        }
    }
}

#[test]
fn independent_slot0_and_slot1_interpolation_modes_and_single_rounding() {
    // `half_mask = 0b0011`: slot 0 (Loc 0) uses PerspectiveCenter f16 with single-rounding RNE tie,
    // while slot 1 (Loc 1) uses Flat (`v_interp_mov_f32`) preserving raw integer/NaN bit patterns.
    let widths = ParamWidths::pack_row_masks([(0, 0b0011, 0xF)]).expect("pack");
    let mut fs_words = Vec::new();
    fs_words.extend(p1ll(3, 0, 0, 0, 0));
    fs_words.extend(p2h(3, 0, 0, 0, 1, 3, false));
    fs_words.extend(p1ll(4, 0, 0, 1, 0));
    fs_words.extend(p2h(3, 0, 0, 1, 1, 4, true));
    fs_words.extend(p1ll(5, 0, 1, 0, 0));
    fs_words.extend(p2h(5, 0, 1, 0, 1, 5, false));
    fs_words.extend(p1ll(6, 0, 1, 1, 0));
    fs_words.extend(p2h(5, 0, 1, 1, 1, 6, true));
    fs_words.push(vintrp(2, 7, 0, 2, 2)); // v_interp_mov_f32 v7, p0, attr0.z
    fs_words.push(vintrp(2, 8, 0, 3, 2)); // v_interp_mov_f32 v8, p0, attr0.w
    fs_words.extend(exp_inst(0, 0xF, [3, 5, 0, 0], true, false));
    fs_words.extend(exp_inst(1, 0x3, [7, 8, 0, 0], false, true));
    fs_words.push(S_ENDPGM);

    let fs_mod = fragment_emit(&fs_words, &widths).expect("split interp modes");
    dump_module("fs_mixed_independent_modes", &fs_mod.words);

    // 1 + 1.5 ulp rounds once in RNE to 0x3C02; slot 1 preserves raw quiet-NaN payload and all-ones.
    let tie = (1.0f32 + 3.0 / 2048.0).to_bits();
    let loc0 = [tie, widen(0x0001), widen(0xFBFF), widen(0x7BFF)];
    let loc1 = [0x7FC0_1234, 0xFFFF_FFFF, 0, 0];
    let mut fs_mem = std::collections::BTreeMap::new();
    let fs_out = eval_spirv_stage(
        &fs_mod.words,
        &[],
        &mut fs_mem,
        &[(30, 0, loc0), (30, 1, loc1)],
    );
    assert_eq!(
        fs_out[&(30, 0)],
        vec![widen(0x3C02), widen(0x0001), widen(0xFBFF), widen(0x7BFF)]
    );
    assert_eq!(fs_out[&(30, 1)][..2], [0x7FC0_1234, 0xFFFF_FFFF]);
}

#[test]
fn compressed_exports_on_mixed_rows_target_half_pairs_only() {
    // `half_mask = 0b0001`: compr EN=0x3 succeeds (writes c0 halves only).
    let w01 = ParamWidths::default().with_half_row_masks([(0, 0b0001)]);
    let vs01 = vertex_emit(
        &prog_exp(&[
            exp_inst(32, 0x3, [0, 0, 0, 0], true, false),
            exp_inst(12, 0xF, [0, 1, 2, 3], false, true),
        ]),
        &w01,
    )
    .expect("compr EN=0x3 on 0b0001");
    dump_module("vs_mixed_compr_0001_en3", &vs01.words);
    let mut mem = std::collections::BTreeMap::new();
    let out = eval_spirv_stage(
        &vs01.words,
        &[],
        &mut mem,
        &[(30, 0, [0x7BFF_0001, 0, 0, 0])],
    );
    assert_eq!(out[&(30, 0)], vec![widen(0x0001), widen(0x7BFF), 0, 0]);

    // `half_mask = 0b0010`: compr EN=0xC writes c1 halves into components 1..=2!
    let w10 = ParamWidths::default().with_half_row_masks([(0, 0b0010)]);
    let vs10 = vertex_emit(
        &prog_exp(&[
            exp_inst(32, 0xC, [0, 1, 0, 0], true, false),
            exp_inst(12, 0xF, [0, 1, 2, 3], false, true),
        ]),
        &w10,
    )
    .expect("compr EN=0xC on 0b0010");
    dump_module("vs_mixed_compr_0010_enc", &vs10.words);
    let mut mem10 = std::collections::BTreeMap::new();
    let out10 = eval_spirv_stage(
        &vs10.words,
        &[],
        &mut mem10,
        &[(30, 0, [0, 0xC000_3C00, 0, 0])],
    );
    assert_eq!(out10[&(30, 0)], vec![0, widen(0x3C00), widen(0xC000), 0]);

    // Mesh `half_mask = 0b0010`: compr EN=0xC writes c1 halves into components 1..=2!
    let ms10 = mesh_emit(
        &mesh_prog_exp(
            &[sop1(3, 124, 0), 0xBF90_0009, vop1(1, 2, 255), 0xC000_3C00],
            &[
                exp_inst(12, 0xF, [2, 2, 2, 2], false, false),
                exp_inst(32, 0xC, [0, 2, 0, 0], true, true),
            ],
        ),
        mesh_shape(4, 4, 2),
        MeshOptions::default(),
        &w10,
    )
    .expect("mesh compr EN=0xC on 0b0010");
    dump_module("ms_mixed_compr_0010_enc", &ms10.words);
    let mut ms_mem = std::collections::BTreeMap::new();
    let ms_out = eval_spirv_stage_wave(&ms10.words, &[4 | (2 << 12)], 4, &mut ms_mem, &[]);
    assert_eq!(ms_out[&(30, 0)][..4], [0, widen(0x3C00), widen(0xC000), 0]);
}

#[test]
fn mixed_row_per_vertex_promotion_reads_slot_and_component() {
    // Unpaired `v_interp_p1_f32` on slot 1 (`attr0.z`) alongside paired f16 on slot 0 (`attr0.x`)
    // under `with_raw_barycentrics(true)` and `half_mask = 0b0011`.
    let widths = ParamWidths::pack_row_masks([(0, 0b0011, 0xF)])
        .expect("pack")
        .with_raw_barycentrics(true);
    let mut fs_words = Vec::new();
    fs_words.extend(p1ll(3, 0, 0, 0, 0));
    fs_words.extend(p2h(3, 0, 0, 0, 1, 3, false));
    fs_words.extend(p1ll(4, 0, 0, 1, 0));
    fs_words.extend(p2h(3, 0, 0, 1, 1, 4, true));
    fs_words.push(vintrp(0, 5, 0, 2, 0)); // unpaired v_interp_p1_f32 attr0.z -> PerVertexKHR on Loc 1
    fs_words.extend(exp_inst(0, 0x3, [3, 3, 0, 0], true, false));
    fs_words.extend(exp_inst(1, 0x1, [5, 0, 0, 0], false, true));
    fs_words.push(S_ENDPGM);

    let fs_mod = fragment_emit(&fs_words, &widths).expect("pv mixed");
    dump_module("fs_mixed_per_vertex_slot1", &fs_mod.words);

    let mut mem = std::collections::BTreeMap::new();
    // BaryCoordKHR = (1-i-j, i, j) -> (0.5, 0.25, 0.25)
    let fs_out = eval_spirv_stage(
        &fs_mod.words,
        &[],
        &mut mem,
        &[
            (
                11,
                5286,
                [0.5f32.to_bits(), 0.25f32.to_bits(), 0.25f32.to_bits(), 0],
            ),
            (30, 0, [widen(0x3C00), widen(0x4000), 0, 0]),
            (30, 1, [1.0f32.to_bits(), 0, 0, 0]),
            (30, 1, [5.0f32.to_bits(), 0, 0, 0]),
            (30, 1, [9.0f32.to_bits(), 0, 0, 0]),
        ],
    );
    assert_eq!(fs_out[&(30, 0)][..2], [widen(0x3C00), widen(0x4000)]);
    // P0 + i*(P1-P0) = 1.0 + 0.25*(5.0 - 1.0) = 2.0
    assert_eq!(fs_out[&(30, 1)][0], 2.0f32.to_bits());
}

#[test]
fn mixed_row_refusals_match_exact_what_strings() {
    // 1. `"half row mask"`
    assert_eq!(
        refusal(ParamWidths::pack_row_masks([(0, 0x10, 0xF)])),
        "half row mask"
    );
    assert_eq!(
        refusal(vertex_emit(
            &prog_exp(&[exp_inst(12, 0xF, [0, 1, 2, 3], false, true)]),
            &ParamWidths::default().with_half_row_masks([(0, 0x10)]),
        )),
        "half row mask"
    );
    assert_eq!(
        refusal(vertex_emit(
            &prog_exp(&[exp_inst(12, 0xF, [0, 1, 2, 3], false, true)]),
            &ParamWidths::default().with_half_row_masks([(0, 0x3), (0, 0x5)]),
        )),
        "half row mask"
    );
    assert_eq!(
        refusal(fragment_emit(
            &prog_exp(&[exp_inst(0, 0xF, [0, 1, 2, 3], false, true)]),
            &ParamWidths::default().with_half_row_masks([(2, 0x80)]),
        )),
        "half row mask"
    );
    assert_eq!(
        refusal(mesh_emit(
            &mesh_prog_exp(
                &[sop1(3, 124, 0), 0xBF90_0009],
                &[exp_inst(12, 0xF, [0, 1, 2, 3], false, true)],
            ),
            mesh_shape(4, 4, 2),
            MeshOptions::default(),
            &ParamWidths::default().with_half_row_masks([(1, 0x1F)]),
        )),
        "half row mask"
    );
    assert_eq!(
        refusal(check_param_link(
            &ParamWidths::default().with_half_row_masks([(0, 0x10)]),
            &ParamWidths::default(),
            &[],
        )),
        "half row mask"
    );

    // 2. `"16-bit row dword"` (slot 1 enabled without split)
    for (mask, en) in [
        (0b0001u8, 0x8u32),
        (0b0001, 0xF),
        (0b0011, 0x4),
        (0b1100, 0x8),
    ] {
        let w = ParamWidths::default().with_half_row_masks([(0, mask)]);
        assert_eq!(
            refusal(vertex_emit(
                &prog_exp(&[exp_inst(32, en, [0, 1, 2, 3], false, true)]),
                &w,
            )),
            "16-bit row dword"
        );
        assert_eq!(
            refusal(mesh_emit(
                &mesh_prog_exp(
                    &[sop1(3, 124, 0), 0xBF90_0009],
                    &[exp_inst(32, en, [0, 1, 2, 3], false, true)],
                ),
                mesh_shape(4, 4, 2),
                MeshOptions::default(),
                &w,
            )),
            "16-bit row dword"
        );
    }

    // 3. Compressed export refusals on mixed rows
    let w01 = ParamWidths::default().with_half_row_masks([(0, 0b0001)]);
    let w1100 = ParamWidths::default().with_half_row_masks([(0, 0b1100)]);
    for (w, en) in [(&w01, 0xCu32), (&w01, 0xF), (&w1100, 0x3)] {
        assert_eq!(
            refusal(vertex_emit(
                &prog_exp(&[exp_inst(32, en, [0, 0, 1, 1], true, true)]),
                w,
            )),
            "16-bit export on a 32-bit row"
        );
        assert_eq!(
            refusal(mesh_emit(
                &mesh_prog_exp(
                    &[sop1(3, 124, 0), 0xBF90_0009],
                    &[exp_inst(32, en, [0, 0, 1, 1], true, true)],
                ),
                mesh_shape(4, 4, 2),
                MeshOptions::default(),
                w,
            )),
            "mesh compressed export"
        );
    }
    assert_eq!(
        refusal(vertex_emit(
            &prog_exp(&[exp_inst(32, 0x1, [0, 0, 0, 0], true, true)]),
            &ParamWidths::default().with_half_row_masks([(0, 0b0011)]),
        )),
        "compressed export enable"
    );

    // 4. Split-row refusals on mixed rows
    assert_eq!(
        refusal(vertex_emit(
            &prog_exp(&[exp_inst(32, 0x7, [0, 1, 2, 0], false, true)]),
            &ParamWidths::default()
                .with_half_row_masks([(0, 0b0001)])
                .with_split_half_row_targets([(0, 2)]),
        )),
        "split half row"
    );
    assert_eq!(
        refusal(vertex_emit(
            &prog_exp(&[exp_inst(32, 0xF, [0, 1, 2, 3], false, true)]),
            &ParamWidths::default()
                .with_half_row_masks([(0, 0b0011)])
                .with_split_half_row_targets([(0, 0)]),
        )),
        "split half row conflict"
    );

    // 5. `pack_row_masks` bounds / conflict / limit
    assert_eq!(
        refusal(ParamWidths::pack_row_masks([(32, 0, 0xF)])),
        "param location"
    );
    assert_eq!(
        refusal(ParamWidths::pack_row_masks([(0, 0, 0xF), (0, 0x3, 0xF)])),
        "param location"
    );
    let over_limit = (0..32u8).map(|r| (r, 0u8, 0xFu8)).chain([(0, 0u8, 0xFu8)]);
    let _ = over_limit;
    let too_many = (0..31u8)
        .map(|r| (r, 0u8, 0xFu8))
        .chain([(31, 0b0011, 0xFu8)]);
    assert_eq!(
        refusal(ParamWidths::pack_row_masks(too_many)),
        "param location limit"
    );

    // 6. Fragment interpolation refusals on mixed rows
    let w_0011 = ParamWidths::pack_row_masks([(0, 0b0011, 0xF)]).unwrap();
    let w_1100_unsplit = ParamWidths::default().with_half_row_masks([(0, 0b1100)]);
    let w_0001_unsplit = ParamWidths::default().with_half_row_masks([(0, 0b0001)]);
    assert_eq!(
        refusal(fragment_emit(
            &[
                p1ll(3, 0, 2, 0, 0)[0],
                p1ll(3, 0, 2, 0, 0)[1],
                p2h(3, 0, 2, 0, 1, 3, false)[0],
                p2h(3, 0, 2, 0, 1, 3, false)[1],
                exp_inst(0, 0xF, [3, 3, 3, 3], false, true)[0],
                exp_inst(0, 0xF, [3, 3, 3, 3], false, true)[1],
                S_ENDPGM,
            ],
            &w_0011,
        )),
        "interp f16 on a 32-bit row"
    );
    assert_eq!(
        refusal(fragment_emit(
            &[
                p1ll(3, 0, 3, 0, 0)[0],
                p1ll(3, 0, 3, 0, 0)[1],
                p2h(3, 0, 3, 0, 1, 3, false)[0],
                p2h(3, 0, 3, 0, 1, 3, false)[1],
                exp_inst(0, 0xF, [3, 3, 3, 3], false, true)[0],
                exp_inst(0, 0xF, [3, 3, 3, 3], false, true)[1],
                S_ENDPGM,
            ],
            &w_1100_unsplit,
        )),
        "interp f16 channel"
    );
    assert_eq!(
        refusal(fragment_emit(
            &[
                vintrp(0, 3, 0, 0, 0),
                vintrp(1, 3, 0, 0, 1),
                exp_inst(0, 0xF, [3, 3, 3, 3], false, true)[0],
                exp_inst(0, 0xF, [3, 3, 3, 3], false, true)[1],
                S_ENDPGM,
            ],
            &w_0011,
        )),
        "interp f32 on a 16-bit row"
    );
    let flat_half = fragment_emit(
        &[
            vintrp(2, 3, 0, 0, 2),
            exp_inst(0, 0xF, [3, 3, 3, 3], false, true)[0],
            exp_inst(0, 0xF, [3, 3, 3, 3], false, true)[1],
            S_ENDPGM,
        ],
        &w_0011,
    )
    .expect("v_interp_mov_f32 on 16-bit channel of mixed row (RFC 0015 F3)");
    for (lo, hi) in [
        (0x0001u32, 0x7BFFu32),
        (0xFBFF, 0x03FF),
        (0x0000, 0x8000),
        (0x7C00, 0xFC00),
    ] {
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage(
            &flat_half.words,
            &[],
            &mut mem,
            &[(30, 0, [widen(lo), widen(hi), 0, 0])],
        );
        assert_eq!(out[&(30, 0)], vec![lo | (hi << 16); 4]);
    }
    // Mixed 0b0010 (chan 0 = 32-bit at comp 0, chan 1 = 16-bit at comp 1..=2)
    let w_0010 = ParamWidths::default().with_half_row_masks([(0, 0b0010)]);
    let flat_mixed = fragment_emit(
        &[
            vintrp(2, 3, 0, 0, 2),
            vintrp(2, 4, 0, 1, 2),
            exp_inst(0, 0xF, [3, 4, 3, 4], false, true)[0],
            exp_inst(0, 0xF, [3, 4, 3, 4], false, true)[1],
            S_ENDPGM,
        ],
        &w_0010,
    )
    .expect("mixed 0b0010 flat read across 32-bit + 16-bit channels");
    let mut mem_m = std::collections::BTreeMap::new();
    let out_m = eval_spirv_stage(
        &flat_mixed.words,
        &[],
        &mut mem_m,
        &[(30, 0, [1.5f32.to_bits(), widen(0x0001), widen(0xFBFF), 0])],
    );
    assert_eq!(
        out_m[&(30, 0)],
        vec![1.5f32.to_bits(), 0xFBFF_0001, 1.5f32.to_bits(), 0xFBFF_0001]
    );
    assert_eq!(
        refusal(fragment_emit(
            &[
                vintrp(2, 3, 0, 3, 2),
                exp_inst(0, 0xF, [3, 3, 3, 3], false, true)[0],
                exp_inst(0, 0xF, [3, 3, 3, 3], false, true)[1],
                S_ENDPGM,
            ],
            &w_0001_unsplit,
        )),
        "split half row"
    );
    // Same-Location conflicting interpolation mode (attr0.x PerspectiveCenter + attr0.y Flat on 0b0001)
    assert_eq!(
        refusal(fragment_emit(
            &[
                p1ll(3, 0, 0, 0, 0)[0],
                p1ll(3, 0, 0, 0, 0)[1],
                p2h(3, 0, 0, 0, 1, 3, false)[0],
                p2h(3, 0, 0, 0, 1, 3, false)[1],
                vintrp(2, 4, 0, 1, 2),
                exp_inst(0, 0xF, [3, 4, 0, 0], false, true)[0],
                exp_inst(0, 0xF, [3, 4, 0, 0], false, true)[1],
                S_ENDPGM,
            ],
            &w_0001_unsplit,
        )),
        "conflicting interpolation mode"
    );

    // 7. `check_param_link` mismatch on `half_mask`
    assert_eq!(
        refusal(check_param_link(
            &ParamWidths::default().with_half_row_masks([(0, 0b0011)]),
            &ParamWidths::default().with_half_row_masks([(0, 0b0001)]),
            &[0],
        )),
        "param width mismatch"
    );
    assert_eq!(
        refusal(check_param_link(
            &ParamWidths::default().with_half_row_masks([(0, 0b0011)]),
            &ParamWidths::with_half_rows([0]),
            &[0],
        )),
        "param width mismatch"
    );
}

#[test]
fn gfxstage_mixed_demo_shaders_match_interpreter_word_for_word() {
    // Word-for-word mirror of `mixed_vertex_words`, `mixed_pixel_words`, and `mixed_mesh_words`
    // in `crates/gantry-host/src/bin/gfxstage/f16split.rs`.
    const MIXED_ROW0_HALVES: [u32; 4] = [0x3C00, 0xC000, 0xFBFF, 0x03FF];
    const MIXED_ROW0_F32: [f32; 2] = [0.25, -1.5];
    const MIXED_ROW1_HALVES: [u32; 2] = [0x0001, 0x7BFF];
    const MIXED_ROW1_F32: [f32; 2] = [3.5, 42.0];
    const MIXED_MESH_ROW0: [[u32; 2]; 2] = [[0xC000_3C00, 0x03FF_FBFF], [0x3555_4000, 0x7BFF_0001]];

    let widths = ParamWidths::pack_row_masks([(0, 0b0011, 0xF), (1, 0b0001, 0x7)]).expect("pack");
    check_param_link(&widths, &widths, &[0, 1]).expect("link");

    let mut vs_words = vec![
        vop1(0x01, 2, 128),
        vop1(0x01, 3, 242),
        vop1(0x01, 4, 255),
        MIXED_ROW0_HALVES[0] | (MIXED_ROW0_HALVES[1] << 16),
        vop1(0x01, 5, 255),
        MIXED_ROW0_HALVES[2] | (MIXED_ROW0_HALVES[3] << 16),
        vop1(0x01, 6, 255),
        MIXED_ROW0_F32[0].to_bits(),
        vop1(0x01, 7, 255),
        MIXED_ROW0_F32[1].to_bits(),
        vop1(0x01, 8, 255),
        MIXED_ROW1_HALVES[0] | (MIXED_ROW1_HALVES[1] << 16),
        vop1(0x01, 9, 255),
        MIXED_ROW1_F32[0].to_bits(),
        vop1(0x01, 10, 255),
        MIXED_ROW1_F32[1].to_bits(),
    ];
    vs_words.extend(exp_inst(32, 0xF, [4, 5, 6, 7], false, false));
    vs_words.extend(exp_inst(33, 0x7, [8, 9, 10, 0], false, false));
    vs_words.extend(exp_inst(12, 0xF, [0, 1, 2, 3], false, true));
    vs_words.push(S_ENDPGM);

    let mut fs_words = Vec::new();
    let channel_pairs = |w: &mut Vec<u32>, attr: u32, chan: u32, d: u32, t: u32| {
        w.extend(p1ll(d, attr, chan, 0, 0));
        w.extend(p2h(d, attr, chan, 0, 1, d, false));
        w.extend(p1ll(t, attr, chan, 1, 0));
        w.extend(p2h(d, attr, chan, 1, 1, t, true));
    };
    channel_pairs(&mut fs_words, 0, 0, 3, 4);
    channel_pairs(&mut fs_words, 0, 1, 5, 6);
    fs_words.push(vintrp(2, 7, 0, 2, 2));
    fs_words.push(vintrp(2, 8, 0, 3, 2));
    channel_pairs(&mut fs_words, 1, 0, 9, 10);
    fs_words.push(vintrp(0, 11, 1, 1, 0));
    fs_words.push(vintrp(1, 11, 1, 1, 1));
    fs_words.push(vintrp(0, 12, 1, 2, 0));
    fs_words.push(vintrp(1, 12, 1, 2, 1));
    fs_words.extend(exp_inst(0, 0xF, [3, 5, 0, 0], true, false));
    fs_words.extend(exp_inst(1, 0xF, [7, 8, 11, 12], false, false));
    fs_words.extend(exp_inst(2, 0x3, [9, 9, 0, 0], true, true));
    fs_words.push(S_ENDPGM);

    let [[a0, a1], [b0, b1]] = MIXED_MESH_ROW0;
    let mut ms_words = vec![
        sop1(3, 124, 0),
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
        vop2(27, 14, 255, 10),
        a0 ^ b0,
        vop2(29, 14, 255, 14),
        a0,
        vop2(27, 17, 255, 10),
        a1 ^ b1,
        vop2(29, 17, 255, 17),
        a1,
        vop1(1, 18, 255),
        MIXED_ROW0_F32[0].to_bits(),
        vop1(1, 19, 255),
        MIXED_ROW0_F32[1].to_bits(),
        vop1(1, 20, 255),
        MIXED_ROW1_HALVES[0] | (MIXED_ROW1_HALVES[1] << 16),
        vop1(1, 21, 255),
        MIXED_ROW1_F32[0].to_bits(),
        vop1(1, 22, 255),
        MIXED_ROW1_F32[1].to_bits(),
        vop2(11, 15, 255, 1),
        0x0030_0C03,
        vop2(37, 15, 255, 15),
        0x0020_0400,
    ];
    ms_words.extend(exp_inst(12, 0xF, [2, 3, 4, 8], false, false));
    ms_words.extend(exp_inst(32, 0xF, [14, 17, 18, 19], false, false));
    ms_words.extend(exp_inst(33, 0x7, [20, 21, 22, 0], false, false));
    ms_words.push(vopc(0xD4, 130, 1));
    ms_words.extend(exp_inst(20, 0x1, [15, 0, 0, 0], false, true));
    ms_words.push(S_ENDPGM);

    let vs_mod = vertex_emit(&vs_words, &widths).expect("demo vs");
    let fs_mod = fragment_emit(&fs_words, &widths).expect("demo fs");
    let ms_mod = mesh_emit(
        &ms_words,
        mesh_shape(32, 6, 2),
        MeshOptions { flip_y: true },
        &widths,
    )
    .expect("demo ms");
    dump_module("vs_gfxstage_mixed_demo", &vs_mod.words);
    dump_module("fs_gfxstage_mixed_demo", &fs_mod.words);
    dump_module("ms_gfxstage_mixed_demo", &ms_mod.words);

    let mut vs_mem = std::collections::BTreeMap::new();
    let vs_out = eval_spirv_stage(
        &vs_mod.words,
        &[],
        &mut vs_mem,
        &[(30, 0, [(-0.5f32).to_bits(), 0.5f32.to_bits(), 0, 0])],
    );
    let loc0: [u32; 4] = vs_out[&(30, 0)].clone().try_into().unwrap();
    let loc1: [u32; 4] = vs_out[&(30, 1)].clone().try_into().unwrap();
    let loc2: [u32; 4] = vs_out[&(30, 2)].clone().try_into().unwrap();
    assert_eq!(loc0, MIXED_ROW0_HALVES.map(widen));
    assert_eq!(
        loc1,
        [
            MIXED_ROW0_F32[0].to_bits(),
            MIXED_ROW0_F32[1].to_bits(),
            0,
            0
        ]
    );
    assert_eq!(
        loc2,
        [
            widen(MIXED_ROW1_HALVES[0]),
            widen(MIXED_ROW1_HALVES[1]),
            MIXED_ROW1_F32[0].to_bits(),
            MIXED_ROW1_F32[1].to_bits(),
        ]
    );

    let mut fs_mem = std::collections::BTreeMap::new();
    let fs_out = eval_spirv_stage(
        &fs_mod.words,
        &[],
        &mut fs_mem,
        &[(30, 0, loc0), (30, 1, loc1), (30, 2, loc2)],
    );
    assert_eq!(fs_out[&(30, 0)], MIXED_ROW0_HALVES.map(widen).to_vec());
    assert_eq!(
        fs_out[&(30, 1)],
        vec![
            MIXED_ROW0_F32[0].to_bits(),
            MIXED_ROW0_F32[1].to_bits(),
            MIXED_ROW1_F32[0].to_bits(),
            MIXED_ROW1_F32[1].to_bits(),
        ]
    );
    assert_eq!(
        fs_out[&(30, 2)],
        vec![
            widen(MIXED_ROW1_HALVES[0]),
            widen(MIXED_ROW1_HALVES[1]),
            0,
            0
        ]
    );

    let mut ms_mem = std::collections::BTreeMap::new();
    let ms_out = eval_spirv_stage_wave(&ms_mod.words, &[6 | (2 << 12)], 32, &mut ms_mem, &[]);
    for (lane, tri) in [(0usize, 0usize), (3, 1)] {
        let m_loc0: [u32; 4] = ms_out[&(30, 0)][lane * 4..lane * 4 + 4].try_into().unwrap();
        let m_loc1: [u32; 4] = ms_out[&(30, 1)][lane * 4..lane * 4 + 4].try_into().unwrap();
        let m_loc2: [u32; 4] = ms_out[&(30, 2)][lane * 4..lane * 4 + 4].try_into().unwrap();
        let want0 = [
            halves(MIXED_MESH_ROW0[tri][0])[0],
            halves(MIXED_MESH_ROW0[tri][0])[1],
            halves(MIXED_MESH_ROW0[tri][1])[0],
            halves(MIXED_MESH_ROW0[tri][1])[1],
        ];
        assert_eq!(m_loc0, want0);
        assert_eq!(
            m_loc1,
            [
                MIXED_ROW0_F32[0].to_bits(),
                MIXED_ROW0_F32[1].to_bits(),
                0,
                0
            ]
        );
        assert_eq!(m_loc2, loc2);
    }
}

#[test]
fn depth_only_fragment_without_vector_io_emits_and_writes_frag_depth() {
    // Regression test for #471 PR #475 review: `exp mrtz` with no vector inputs,
    // colour outputs, or image operations leaves `v4float_type == None` and must
    // still emit valid SPIR-V writing `FragDepth`.
    let depth_bits = 0.25f32.to_bits();
    let words = vec![
        vop1(0x01, 0, 255), // v_mov_b32 v0, 0.25
        depth_bits,
        exp_inst(8, 0x1, [0, 0, 0, 0], false, true)[0],
        exp_inst(8, 0x1, [0, 0, 0, 0], false, true)[1],
        S_ENDPGM,
    ];
    let module = fragment_emit(&words, &ParamWidths::default()).expect("depth-only fragment");
    dump_module("fs_depth_only_no_v4", &module.words);

    let mut mem = std::collections::BTreeMap::new();
    let out = eval_spirv_stage(&module.words, &[], &mut mem, &[]);
    assert_eq!(out[&(11, 22)], vec![depth_bits]);
}
