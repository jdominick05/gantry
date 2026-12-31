//! Address operand order, non-sequential address (NSA) & overflow, and packed
//! 16-bit (`a16` / `_g16`) layout tests for GFX10.3 MIMG instructions.
//!
//! Covers AMD "RDNA 2" ISA Reference Guide §8.2 / Table 44 (operand ordering:
//! `offset`, `bias`, `compare`, `ddx`, `ddy`, `coords`, `slice`, `lod`/`clamp`)
//! and LLVM `AMDGPUBaseInfo.cpp::getAddrSizeMIMGOp` (`HasG16` independence of
//! `a16` and `_g16` on GFX10.3).

use super::image::{
    assert_no_16bit_caps, interp, mimg_word0_op, mimg_word1, push_root_constants,
    store_dwords_to_buf,
};
use super::*;
use crate::gfx10::{Fields, Operand, decode};
use crate::ir::Reg;

fn mov_lit(w: &mut Vec<u32>, vreg: u32, lit: u32) {
    w.extend([0x7E00_02FF | (vreg << 17), lit]);
}

const fn pack16(lo: u16, hi: u16) -> u32 {
    (lo as u32) | ((hi as u32) << 16)
}

/// Encode an MIMG instruction using sequential (`nsize = 0`) or NSA
/// (`nsize = 1..=3`) address encoding. When `vaddrs.len() == 1`, sequential
/// mode is used; otherwise explicit NSA words are emitted (supporting NSA
/// overflow where the final slot starts a trailing sequential range).
#[allow(clippy::too_many_arguments)]
fn encode_mimg(
    opcode: u32,
    dim: u32,
    dmask: u32,
    unorm: bool,
    word0_flags: u32,
    vdata: u8,
    vaddrs: &[u8],
    rsrc: u8,
    srsrc: Option<u8>,
    a16: bool,
    d16: bool,
) -> Vec<u32> {
    assert!(!vaddrs.is_empty());
    let nsize: u32 = if vaddrs.len() == 1 {
        0
    } else {
        (vaddrs.len() - 1).div_ceil(4).min(3) as u32
    };
    let w0 = mimg_word0_op(opcode, dim, dmask, unorm) | (nsize << 1) | word0_flags;
    let mut w1 = mimg_word1(vdata, vaddrs[0], rsrc, a16);
    if let Some(s) = srsrc {
        w1 |= (u32::from(s) >> 2) << 21;
    }
    if d16 {
        w1 |= 1 << 31;
    }
    let mut out = vec![w0, w1];
    for chunk_idx in 0..nsize as usize {
        let base = 1 + 4 * chunk_idx;
        let mut word = 0u32;
        for slot in 0..4 {
            if let Some(&reg) = vaddrs.get(base + slot) {
                word |= u32::from(reg) << (8 * slot);
            }
        }
        out.push(word);
    }
    out
}

fn decoded_addr_dwords(opcode: u32, dim: u32, a16: bool) -> (String, u8, u8) {
    let words = [
        mimg_word0_op(opcode, dim, 0xF, false),
        mimg_word1(0, 0, 0, a16),
        0xBF81_0000, // s_endpgm: `decode` walks the code to an end
    ];
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let inst = decode(&bytes).expect("decode MIMG").remove(0);
    let Fields::Image { data, addr, .. } = inst.fields(false) else {
        panic!("expected Fields::Image for {opcode:#x}");
    };
    let Operand::Vector {
        dwords: data_dw, ..
    } = data
    else {
        panic!("expected vector data");
    };
    let addr_dw: u8 = addr
        .iter()
        .map(|op| match *op {
            Operand::Vector { dwords, .. } => dwords,
            _ => panic!("expected vector addr"),
        })
        .sum();
    (inst.name().unwrap_or("").to_string(), addr_dw, data_dw)
}

#[test]
fn mimg_decoder_and_ir_address_counts_follow_gfx103_table44() {
    // Verify GFX10.3 A16/G16 independence and exact Table 44 address counts
    // across all 8 MIMG dims (0=1D, 1=2D, 2=3D, 3=Cube, 4=1DArray, 5=2DArray,
    // 6=2DMS, 7=2DMSArray).
    let expected_load: [(u32, u8, u8); 8] = [
        (0, 1, 1), // 1D: x
        (1, 2, 1), // 2D: x, y
        (2, 3, 2), // 3D: x, y, z
        (3, 3, 2), // Cube: x, y, face
        (4, 2, 1), // 1DArray: x, slice
        (5, 3, 2), // 2DArray: x, y, slice
        (6, 3, 2), // 2DMS: x, y, sample
        (7, 4, 2), // 2DMSArray: x, y, slice, sample
    ];
    for (dim, a32, a16) in expected_load {
        assert_eq!(
            decoded_addr_dwords(0x000, dim, false).1,
            a32,
            "load dim={dim} a16=0"
        );
        assert_eq!(
            decoded_addr_dwords(0x000, dim, true).1,
            a16,
            "load dim={dim} a16=1"
        );
        assert_eq!(
            decoded_addr_dwords(0x008, dim, false).1,
            a32,
            "store dim={dim} a16=0"
        );
        assert_eq!(
            decoded_addr_dwords(0x008, dim, true).1,
            a16,
            "store dim={dim} a16=1"
        );
        assert_eq!(
            decoded_addr_dwords(0x011, dim, false).1,
            a32,
            "atomic dim={dim} a16=0"
        );
        assert_eq!(
            decoded_addr_dwords(0x011, dim, true).1,
            a16,
            "atomic dim={dim} a16=1"
        );
        // image_load_mip / image_store_mip add 1 packed mip dword.
        let mip32 = a32 + 1;
        let mip16 = mip32.div_ceil(2);
        assert_eq!(
            decoded_addr_dwords(0x001, dim, false).1,
            mip32,
            "load_mip dim={dim} a16=0"
        );
        assert_eq!(
            decoded_addr_dwords(0x001, dim, true).1,
            mip16,
            "load_mip dim={dim} a16=1"
        );
        assert_eq!(
            decoded_addr_dwords(0x009, dim, false).1,
            mip32,
            "store_mip dim={dim} a16=0"
        );
        assert_eq!(
            decoded_addr_dwords(0x009, dim, true).1,
            mip16,
            "store_mip dim={dim} a16=1"
        );
        // image_get_resinfo always takes 1 address dword (mip), even with a16=1.
        assert_eq!(
            decoded_addr_dwords(0x00e, dim, false).1,
            1,
            "resinfo dim={dim} a16=0"
        );
        assert_eq!(
            decoded_addr_dwords(0x00e, dim, true).1,
            1,
            "resinfo dim={dim} a16=1"
        );
    }

    // GFX10.3 A16 vs G16 independence on gradient ops:
    //   dim  derivs  coords  _d(a16=0) _d(a16=1) _d_g16(a16=0) _d_g16(a16=1)
    //   1D     1       1         3         3           3             3
    //   2D     2       2         6         5           4             3
    //   3D     3       3         9         8           7             6
    //   Cube   2       3         7         6           5             4
    //   1DArr  1       2         4         3           4             3
    //   2DArr  2       3         7         6           5             4
    let grad_table: [(u32, u8, u8, u8, u8); 6] = [
        (0, 3, 3, 3, 3),
        (1, 6, 5, 4, 3),
        (2, 9, 8, 7, 6),
        (3, 7, 6, 5, 4),
        (4, 4, 3, 4, 3),
        (5, 7, 6, 5, 4),
    ];
    for (dim, d0, d1, g0, g1) in grad_table {
        for (op_d, op_g) in [(0x022u32, 0x0a2u32), (0x068, 0x0e8)] {
            assert_eq!(
                decoded_addr_dwords(op_d, dim, false).1,
                d0,
                "op={op_d:#x} dim={dim} a16=0"
            );
            assert_eq!(
                decoded_addr_dwords(op_d, dim, true).1,
                d1,
                "op={op_d:#x} dim={dim} a16=1"
            );
            assert_eq!(
                decoded_addr_dwords(op_g, dim, false).1,
                g0,
                "op={op_g:#x} dim={dim} a16=0"
            );
            assert_eq!(
                decoded_addr_dwords(op_g, dim, true).1,
                g1,
                "op={op_g:#x} dim={dim} a16=1"
            );
        }
    }

    // With _c + _o + _cl (2D: offset + compare + grads + coords + clamp):
    //   _c_d_cl_o (0x03b): a16=0 -> 2 + 4 + 3 = 9; a16=1 -> 2 + 4 + ceil(3/2) = 8
    //   _c_d_cl_o_g16 (0x0bb): a16=0 -> 2 + 2 + 3 = 7; a16=1 -> 2 + 2 + 2 = 6
    assert_eq!(decoded_addr_dwords(0x03b, 1, false).1, 9);
    assert_eq!(decoded_addr_dwords(0x03b, 1, true).1, 8);
    assert_eq!(decoded_addr_dwords(0x0bb, 1, false).1, 7);
    assert_eq!(decoded_addr_dwords(0x0bb, 1, true).1, 6);
    assert_eq!(decoded_addr_dwords(0x0ef, 1, false).1, 7);
    assert_eq!(decoded_addr_dwords(0x0ef, 1, true).1, 6);
}

#[test]
fn mimg_address_order_every_modifier_combination_executes() {
    let (root, bindings) = push_root_constants(14);

    // Part A (Compute): verify distinct values at every slot of:
    //  1. (offset, compare, coords, lod): 2D image_sample_c_l_o (0x03c)
    //  2. (offset, compare, ddx, ddy, coords, clamp): 2D image_sample_c_d_cl_o (0x03b)
    //  3. (offset, ddx, ddy, coords, clamp): 3D image_sample_d_cl_o (0x033)
    //  4. (coords, slice, mip): 2DArray image_load_mip (0x001) a16=0 and a16=1
    //  5. (offset, compare, coords, lod): 2D image_gather4_c_l_o (0x05c) a16=0
    let mut w = Vec::new();
    // 1. image_sample_c_l_o 2D: v0=offset(+1,-1)=0x3F01, v1=dref(0.4), v2=u(0.125), v3=v(0.625), v4=lod(1.5)
    //    texel = (floor(0.125*4)+1, floor(0.625*4)-1) = (1, 1)
    mov_lit(&mut w, 0, (0x3F << 8) | 0x01);
    mov_lit(&mut w, 1, 0.4f32.to_bits());
    mov_lit(&mut w, 2, 0.125f32.to_bits());
    mov_lit(&mut w, 3, 0.625f32.to_bits());
    mov_lit(&mut w, 4, 1.5f32.to_bits());
    w.extend(encode_mimg(
        0x03c,
        1,
        0x1,
        false,
        0,
        20,
        &[0],
        0,
        Some(8),
        false,
        false,
    ));

    // 2. image_sample_c_d_cl_o 2D: v5=offset(+2,+1)=0x0102, v6=dref(0.75),
    //    v7=ddx.x(0.125), v8=ddx.y(0.25), v9=ddy.x(0.375), v10=ddy.y(0.5),
    //    v11=u(0.125), v12=v(0.125), v13=clamp(0.75) -> texel (0+2, 0+1) = (2, 1)
    mov_lit(&mut w, 5, (0x01 << 8) | 0x02);
    mov_lit(&mut w, 6, 0.75f32.to_bits());
    mov_lit(&mut w, 7, 0.125f32.to_bits());
    mov_lit(&mut w, 8, 0.25f32.to_bits());
    mov_lit(&mut w, 9, 0.375f32.to_bits());
    mov_lit(&mut w, 10, 0.5f32.to_bits());
    mov_lit(&mut w, 11, 0.125f32.to_bits());
    mov_lit(&mut w, 12, 0.125f32.to_bits());
    mov_lit(&mut w, 13, 0.75f32.to_bits());
    w.extend(encode_mimg(
        0x03b,
        1,
        0x1,
        false,
        0,
        21,
        &[5],
        0,
        Some(8),
        false,
        false,
    ));

    // 3. image_sample_d_cl_o 3D: v30=offset(+1,0,+1)=0x010001,
    //    v[31:33]=ddx(0.25, 0.5, 0.75), v[34:36]=ddy(1.0, 1.25, 1.5),
    //    v[37:39]=coords(0.25, 0.75, 0.25), v40=clamp(2.25)
    //    on 2x2x2 3D texture: base (0, 1, 0) + offset (1, 0, 1) = (1, 1, 1)
    mov_lit(&mut w, 30, (1 << 16) | 1);
    mov_lit(&mut w, 31, 0.25f32.to_bits());
    mov_lit(&mut w, 32, 0.5f32.to_bits());
    mov_lit(&mut w, 33, 0.75f32.to_bits());
    mov_lit(&mut w, 34, 1.0f32.to_bits());
    mov_lit(&mut w, 35, 1.25f32.to_bits());
    mov_lit(&mut w, 36, 1.5f32.to_bits());
    mov_lit(&mut w, 37, 0.25f32.to_bits());
    mov_lit(&mut w, 38, 0.75f32.to_bits());
    mov_lit(&mut w, 39, 0.25f32.to_bits());
    mov_lit(&mut w, 40, 2.25f32.to_bits());
    w.extend(encode_mimg(
        0x033,
        2,
        0xF,
        false,
        0,
        22,
        &[30],
        0,
        Some(8),
        false,
        false,
    ));

    // 4. image_load_mip 2DArray a16=1: v42=(x=1 | y=0<<16), v43=(slice=1 | mip=1<<16)
    mov_lit(&mut w, 42, 1);
    mov_lit(&mut w, 43, (1 << 16) | 1);
    w.extend(encode_mimg(
        0x001,
        5,
        0x1,
        true,
        0,
        26,
        &[42],
        0,
        None,
        true,
        false,
    ));

    // Store outputs v20 (0x6000), v21 (0x6004), v[22:25] (0x6010), v26 (0x6020).
    mov_lit(&mut w, 50, 0x6000);
    store_dwords_to_buf(&mut w, 50, 20, 2, 12);
    mov_lit(&mut w, 50, 0x6010);
    store_dwords_to_buf(&mut w, 50, 22, 4, 12);
    mov_lit(&mut w, 50, 0x6020);
    store_dwords_to_buf(&mut w, 50, 26, 1, 12);
    w.push(0xBF81_0000);

    let comp_mod = emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
        .expect("emit address order compute");
    validate_vulkan_spirv("image_addr_1", &comp_mod.words);
    assert_no_16bit_caps(&comp_mod.words);

    let mut tex2d = vec![[0u32; 4]; 16];
    tex2d[1 * 4 + 1] = [0.6f32.to_bits(), 0, 0, 0]; // 0.4 < 0.6 -> 1.0
    tex2d[1 * 4 + 2] = [0.2f32.to_bits(), 0, 0, 0]; // 0.75 < 0.2 -> 0.0
    let mut tex3d = vec![[0u32; 4]; 8];
    tex3d[1 * 4 + 1 * 2 + 1] = [101, 102, 103, 104]; // (1, 1, 1)
    let mut mip1_2da = vec![[0u32; 4]; 8]; // 2x2x2 at mip 1
    mip1_2da[1 * 4 + 0 * 2 + 1] = [777, 0, 0, 0]; // slice=1, x=1, y=0
    let mut env = interp::Env {
        push: vec![1, 0, 0, 0x9000_0FAC, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        sampled_2d: HashMap::from([(1, (4, 4, tex2d))]),
        sampled_3d: HashMap::from([(1, (2, 2, 2, tex3d))]),
        sampled_2d_array: HashMap::from([(1, (4, 4, 2, vec![[0; 4]; 32]))]),
        sampled_mips: HashMap::from([((1, 1), (2, 2, 2, mip1_2da))]),
        mip_levels: HashMap::from([(1, 2)]),
        ..Default::default()
    };
    interp::run(&comp_mod.words, &mut env);
    assert_eq!(
        env.memory[&0x6000],
        1.0f32.to_bits(),
        "sample_c_l_o dref pass"
    );
    assert_eq!(
        env.memory[&0x6004],
        0.0f32.to_bits(),
        "sample_c_d_cl_o dref fail"
    );
    assert_eq!(env.memory[&0x6010], 101);
    assert_eq!(env.memory[&0x6014], 102);
    assert_eq!(env.memory[&0x6018], 103);
    assert_eq!(env.memory[&0x601C], 104);
    assert_eq!(
        env.memory[&0x6020], 777,
        "load_mip 2DArray a16=1 slice=1 mip=1"
    );
    assert_eq!(env.last_lod, Some(1.5));
    assert_eq!(env.last_offset, Some(vec![1, 0, 1]));
    assert_eq!(env.last_min_lod, Some(2.25));
    assert_eq!(
        env.last_grad,
        Some((vec![0.25, 0.5, 0.75], vec![1.0, 1.25, 1.5]))
    );

    // Part B (Fragment): verify ALL FIVE of (offset, bias, compare, coords, clamp)
    // in one instruction: 2D image_sample_c_b_cl_o (0x03e)!
    let mut fw = Vec::new();
    // v0=offset(+1,+2)=0x0201, v1=bias(0.75), v2=compare(0.3), v3=u(0.125), v4=v(0.125), v5=clamp(0.5)
    mov_lit(&mut fw, 0, (0x02 << 8) | 0x01);
    mov_lit(&mut fw, 1, 0.75f32.to_bits());
    mov_lit(&mut fw, 2, 0.3f32.to_bits());
    mov_lit(&mut fw, 3, 0.125f32.to_bits());
    mov_lit(&mut fw, 4, 0.125f32.to_bits());
    mov_lit(&mut fw, 5, 0.5f32.to_bits());
    fw.extend(encode_mimg(
        0x03e,
        1,
        0x1,
        false,
        0,
        10,
        &[0],
        0,
        Some(8),
        false,
        false,
    ));
    fw.extend([
        0xF800_000F,
        (10 << 24) | (10 << 16) | (10 << 8) | 10,
        0xBF81_0000,
    ]);
    let frag_mod = emit_fragment_root(&build(&fw, false), &no_io(), &root, &bindings)
        .expect("emit fragment sample_c_b_cl_o");
    validate_vulkan_spirv("image_addr_2", &frag_mod.words);
    let mut ftex = vec![[0u32; 4]; 16];
    ftex[2 * 4 + 1] = [0.8f32.to_bits(), 0, 0, 0]; // (0+1, 0+2) = (1, 2): 0.3 < 0.8 -> 1.0
    let mut fenv = interp::Env {
        push: vec![1, 0, 0, 0x9000_0FAC, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        sampled_2d: HashMap::from([(1, (4, 4, ftex))]),
        ..Default::default()
    };
    interp::run(&frag_mod.words, &mut fenv);
    assert_eq!(fenv.last_offset, Some(vec![1, 2]));
    assert_eq!(fenv.last_bias, Some(0.75));
    assert_eq!(fenv.last_min_lod, Some(0.5));
    assert_eq!(fenv.outputs[&0][0], 1.0f32.to_bits());
}

#[test]
fn mimg_nsa_and_nsa_overflow_address_order_executes() {
    let (root, bindings) = push_root_constants(14);

    // 3D image_sample_d_cl_o (0x033) takes 11 address dwords:
    //   [offset, ddx.x, ddx.y, ddx.z, ddy.x, ddy.y, ddy.z, u, v, w, clamp]
    // Test BOTH:
    //   (A) NSA overflow (`nsize = 2`, 9 explicit slots; slot 8 starts a
    //       3-VGPR sequential range `[v50, v51, v52]` holding `(v, w, clamp)`)
    //   (B) Full NSA (`nsize = 3`, all 11 slots non-sequential scattered VGPRs!)
    let mut w = Vec::new();
    // Place scattered values at non-adjacent VGPRs so sequential indexing would fail.
    mov_lit(&mut w, 40, (1 << 8) | 1); // offset (+1, +1, 0)
    mov_lit(&mut w, 2, 0.125f32.to_bits()); // ddx.x
    mov_lit(&mut w, 7, 0.25f32.to_bits()); // ddx.y
    mov_lit(&mut w, 3, 0.375f32.to_bits()); // ddx.z
    mov_lit(&mut w, 9, 0.5f32.to_bits()); // ddy.x
    mov_lit(&mut w, 5, 0.625f32.to_bits()); // ddy.y
    mov_lit(&mut w, 11, 0.75f32.to_bits()); // ddy.z
    mov_lit(&mut w, 1, 0.25f32.to_bits()); // u -> 0 (+1 = 1)
    // Sequential overflow tail at v[50:52]:
    mov_lit(&mut w, 50, 0.25f32.to_bits()); // v -> 0 (+1 = 1)
    mov_lit(&mut w, 51, 0.75f32.to_bits()); // w -> 1 (+0 = 1)
    mov_lit(&mut w, 52, 1.75f32.to_bits()); // clamp
    // Scattered tail for nsize=3:
    mov_lit(&mut w, 15, 0.25f32.to_bits()); // v
    mov_lit(&mut w, 19, 0.75f32.to_bits()); // w
    mov_lit(&mut w, 23, 2.5f32.to_bits()); // clamp

    // (A) nsize=2 overflow: 9 explicit entries, entry 8 is v50 covering v[50:52].
    let nsa_overflow = encode_mimg(
        0x033,
        2,
        0xF,
        false,
        0,
        60,
        &[40, 2, 7, 3, 9, 5, 11, 1, 50],
        0,
        Some(8),
        false,
        false,
    );
    assert_eq!(nsa_overflow.len(), 4, "nsize=2 emits 2 extra NSA dwords");
    w.extend_from_slice(&nsa_overflow);

    // (B) nsize=3 full NSA: 11 explicit scattered VGPRs.
    let nsa_full = encode_mimg(
        0x033,
        2,
        0xF,
        false,
        0,
        64,
        &[40, 2, 7, 3, 9, 5, 11, 1, 15, 19, 23],
        0,
        Some(8),
        false,
        false,
    );
    assert_eq!(nsa_full.len(), 5, "nsize=3 emits 3 extra NSA dwords");
    w.extend_from_slice(&nsa_full);

    mov_lit(&mut w, 70, 0x6000);
    store_dwords_to_buf(&mut w, 70, 60, 4, 12);
    mov_lit(&mut w, 70, 0x6010);
    store_dwords_to_buf(&mut w, 70, 64, 4, 12);
    w.push(0xBF81_0000);

    let prog = build(&w, false);
    let mimg_insts: Vec<&crate::ir::Inst> = prog.blocks[0]
        .insts
        .iter()
        .filter(|i| i.name() == "image_sample_d_cl_o")
        .collect();
    assert_eq!(mimg_insts.len(), 2);
    // Verify IR reads v50, v51, v52 on the NSA-overflow instruction.
    for reg in [40, 2, 7, 3, 9, 5, 11, 1, 50, 51, 52] {
        assert!(
            mimg_insts[0].read(Reg::V(reg)).is_some(),
            "NSA overflow must read v{reg}"
        );
    }

    let module = emit_compute_root(&prog, &no_io(), &root, &bindings, [1, 1, 1], 0)
        .expect("emit NSA and NSA overflow");
    validate_vulkan_spirv("image_addr_3", &module.words);
    let mut tex3d = vec![[0u32; 4]; 8];
    tex3d[1 * 4 + 1 * 2 + 1] = [31, 32, 33, 34]; // (1, 1, 1)
    let mut env = interp::Env {
        push: vec![1, 0, 0, 0x9000_0FAC, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        sampled_3d: HashMap::from([(1, (2, 2, 2, tex3d))]),
        ..Default::default()
    };
    interp::run(&module.words, &mut env);
    for base in [0x6000u64, 0x6010] {
        assert_eq!(env.memory[&base], 31);
        assert_eq!(env.memory[&(base + 4)], 32);
        assert_eq!(env.memory[&(base + 8)], 33);
        assert_eq!(env.memory[&(base + 12)], 34);
    }
    assert_eq!(env.last_min_lod, Some(2.5));
    assert_eq!(
        env.last_grad,
        Some((vec![0.125, 0.25, 0.375], vec![0.5, 0.625, 0.75]))
    );
}

#[test]
fn mimg_packed_a16_and_g16_pairs_all_dims_execute() {
    let (root, bindings) = push_root_constants(14);

    // Exercise ALL FOUR `(a16, g16)` combinations on 1D, 2D, 3D, Cube:
    //   1. 1D  image_sample_d_g16 (a16=0, g16=1): odd derivative padding ignored!
    //   2. 2D  image_sample_d_cl_g16 (a16=1, g16=1): packed grads + packed (u,v) + (clamp, pad)
    //   3. 3D  image_sample_d_g16 (a16=0, g16=1): 2 dwords/axis grads + 3 f32 coords
    //   4. 3D  image_sample_d_g16 (a16=1, g16=1): 2 dwords/axis grads + 2 packed coord dwords
    //   5. 2D  image_sample_d     (a16=1, g16=0): 4 f32 grad dwords + 1 packed coord dword!
    //   6. Cube image_sample_d_g16 (a16=1, g16=1): 1 dword/axis grads + 2 packed (s,t),(face,pad)
    let mut w = Vec::new();
    // Case 1: 1D image_sample_d_g16 a16=0: v0=(0.25, junk), v1=(0.5, junk), v2=u(0.75)
    mov_lit(&mut w, 0, pack16(0x3400, 0x7E00)); // junk NaN in unused high half!
    mov_lit(&mut w, 1, pack16(0x3800, 0x7E00));
    mov_lit(&mut w, 2, 0.75f32.to_bits());
    w.extend(encode_mimg(
        0x0a2,
        0,
        0x1,
        false,
        0,
        40,
        &[0],
        0,
        Some(8),
        false,
        false,
    ));

    // Case 2: 2D image_sample_d_cl_g16 a16=1:
    //   v4=(ddx.x=0.125, ddx.y=0.25), v5=(ddy.x=0.5, ddy.y=0.75),
    //   v6=(u=0.75, v=0.25), v7=(clamp=1.5, junk)
    mov_lit(&mut w, 4, pack16(0x3000, 0x3400));
    mov_lit(&mut w, 5, pack16(0x3800, 0x3A00));
    mov_lit(&mut w, 6, pack16(0x3A00, 0x3400));
    mov_lit(&mut w, 7, pack16(0x3E00, 0x7E00));
    w.extend(encode_mimg(
        0x0a3,
        1,
        0x1,
        false,
        0,
        41,
        &[4],
        0,
        Some(8),
        true,
        false,
    ));

    // Case 3: 3D image_sample_d_g16 a16=0:
    //   v8=(0.25, 0.5), v9=(0.75, junk), v10=(1.0, 1.5), v11=(2.0, junk),
    //   v12=0.75, v13=0.25, v14=0.75 -> (1, 0, 1)
    mov_lit(&mut w, 8, pack16(0x3400, 0x3800));
    mov_lit(&mut w, 9, pack16(0x3A00, 0x7E00));
    mov_lit(&mut w, 10, pack16(0x3C00, 0x3E00));
    mov_lit(&mut w, 11, pack16(0x4000, 0x7E00));
    mov_lit(&mut w, 12, 0.75f32.to_bits());
    mov_lit(&mut w, 13, 0.25f32.to_bits());
    mov_lit(&mut w, 14, 0.75f32.to_bits());
    w.extend(encode_mimg(
        0x0a2,
        2,
        0x1,
        false,
        0,
        42,
        &[8],
        0,
        Some(8),
        false,
        false,
    ));

    // Case 4: 3D image_sample_d_g16 a16=1:
    //   v16=(0.125, 0.25), v17=(0.5, junk), v18=(0.75, 1.0), v19=(1.25, junk),
    //   v20=(0.75, 0.25), v21=(0.75, junk)
    mov_lit(&mut w, 16, pack16(0x3000, 0x3400));
    mov_lit(&mut w, 17, pack16(0x3800, 0x7E00));
    mov_lit(&mut w, 18, pack16(0x3A00, 0x3C00));
    mov_lit(&mut w, 19, pack16(0x3D00, 0x7E00));
    mov_lit(&mut w, 20, pack16(0x3A00, 0x3400));
    mov_lit(&mut w, 21, pack16(0x3A00, 0x7E00));
    w.extend(encode_mimg(
        0x0a2,
        2,
        0x1,
        false,
        0,
        43,
        &[16],
        0,
        Some(8),
        true,
        false,
    ));

    // Case 5: 2D image_sample_d a16=1 (g16=0!): 32-bit grads in v[22:25], packed (u,v) in v26!
    mov_lit(&mut w, 22, 0.125f32.to_bits());
    mov_lit(&mut w, 23, 0.25f32.to_bits());
    mov_lit(&mut w, 24, 0.5f32.to_bits());
    mov_lit(&mut w, 25, 0.75f32.to_bits());
    mov_lit(&mut w, 26, pack16(0x3A00, 0x3400)); // u=0.75, v=0.25 -> (1, 0)
    w.extend(encode_mimg(
        0x022,
        1,
        0x1,
        false,
        0,
        44,
        &[22],
        0,
        Some(8),
        true,
        false,
    ));

    // Case 6: Cube image_sample_d_g16 a16=1:
    //   v28=(ds/dh=0.25, dt/dh=0.5), v29=(ds/dv=0.5, dt/dv=0.25),
    //   v30=(s=1.5, t=1.5), v31=(face=4.0, junk)
    mov_lit(&mut w, 28, pack16(0x3400, 0x3800));
    mov_lit(&mut w, 29, pack16(0x3800, 0x3400));
    mov_lit(&mut w, 30, pack16(0x3E00, 0x3E00));
    mov_lit(&mut w, 31, pack16(0x4400, 0x7E00));
    w.extend(encode_mimg(
        0x0a2,
        3,
        0x1,
        false,
        0,
        45,
        &[28],
        0,
        Some(8),
        true,
        false,
    ));

    mov_lit(&mut w, 50, 0x6000);
    store_dwords_to_buf(&mut w, 50, 40, 6, 12);
    w.push(0xBF81_0000);

    let module = emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
        .expect("emit packed a16/g16");
    validate_vulkan_spirv("image_addr_4", &module.words);
    assert_no_16bit_caps(&module.words);

    let mut tex3d = vec![[0u32; 4]; 8];
    tex3d[1 * 4 + 0 * 2 + 1] = [333, 0, 0, 0]; // (1, 0, 1)
    let mut env = interp::Env {
        push: vec![1, 0, 0, 0x9000_0FAC, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        sampled_1d: HashMap::from([(1, (4, vec![[10; 4], [20; 4], [30; 4], [40; 4]]))]),
        sampled_2d: HashMap::from([(1, (2, 2, vec![[11; 4], [22; 4], [33; 4], [44; 4]]))]),
        sampled_3d: HashMap::from([(1, (2, 2, 2, tex3d))]),
        sampled_cube: HashMap::from([(
            1,
            (1, 1, vec![[1; 4], [2; 4], [3; 4], [4; 4], [555; 4], [6; 4]]),
        )]),
        ..Default::default()
    };
    interp::run(&module.words, &mut env);
    assert_eq!(env.memory[&0x6000], 40, "1D d_g16 a16=0");
    assert_eq!(env.memory[&0x6004], 22, "2D d_cl_g16 a16=1");
    assert_eq!(env.memory[&0x6008], 333, "3D d_g16 a16=0");
    assert_eq!(env.memory[&0x600C], 333, "3D d_g16 a16=1");
    assert_eq!(env.memory[&0x6010], 22, "2D d a16=1 (g16=0)");
    assert_eq!(env.memory[&0x6014], 555, "Cube d_g16 a16=1 face 4");
    assert_eq!(env.last_min_lod, Some(1.5));
    // Face 4 (+Z): du = 2*ds, dv = 2*dt, map_vec3(du, dv, 0, 0) = (du, -dv, 0)
    assert_eq!(
        env.last_grad,
        Some((vec![0.5, -1.0, 0.0], vec![1.0, -0.5, 0.0]))
    );
}
