//! RFC 0017 BV3 2-level synthetic BVH stack-walk hardware proof (5 box32 nodes
//! + 16 triangle nodes, 64 rays compared bit-for-bit against the direct
//! 16-triangle pure-Rust oracle with zero box tests and zero stack).

use super::{
    dispatch_and_readback, f32_aabb, make_tsharp, put_box32, ref_tri_intersect, Ray, DEADLINE_NS,
    LANES, OUT_BYTES_16,
};
use anyhow::{ensure, Result};
use gantry_host_api::command::{Barrier, BufferCopy, BufferRange, CommandListKind, SubmitDesc};
use gantry_host_api::handle::RootSignatureId;
use gantry_host_api::pipeline::{ComputePipelineDesc, ShaderCode, ShaderDesc, ShaderStage};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};
use gantry_host_api::HostGpu;
use gfx10_spv::spirv::BvhSpec;
use std::collections::BTreeMap;

const WALK_GRANULES: usize = 26; // 1 root box32 (2) + 4 child box32 (8) + 16 tri nodes (16)
const WALK_ALLOC_BYTES: u64 = (WALK_GRANULES * 64 + 256) as u64;

/// Build the lane-local wave32 2-level BVH stack-walk compute shader using
/// bounded per-lane `scratch_store_dword` / `scratch_load_dword` and
/// `image_bvh_intersect_ray` (exact mirror of `spirv/tests/bvh.rs`).
pub(super) fn build_walk_words() -> Vec<u32> {
    let scratch_op = |op: u32, vdst: u8, vaddr: u8, vdata: u8| -> [u32; 2] {
        [
            0xDC00_0000 | ((op & 0x7F) << 18) | (1 << 14),
            (u32::from(vdst) << 24)
                | (125u32 << 16) // NULL
                | (u32::from(vdata) << 8)
                | u32::from(vaddr),
        ]
    };

    let mut w: Vec<u32> = vec![
        0xF428_0302,
        0xFA00_0000, // s_buffer_load_dwordx4 s[12:15], s[4:7], null
        0x3402_0086, // v_lshlrev_b32 v1, 6, v0
        0xE038_1000,
        0x7D02_1001, // buffer_load_dwordx4 v[16:19], v1, s[8:11], null offen offset:0
        0xE038_1010,
        0x7D02_1401, // buffer_load_dwordx4 v[20:23], v1, s[8:11], null offen offset:16
        0xE038_1020,
        0x7D02_1801, // buffer_load_dwordx4 v[24:27], v1, s[8:11], null offen offset:32
        0x7E04_0280, // v_mov_b32 v2, 0
        0x7E16_0280, // v_mov_b32 v11, 0
    ];
    w.extend(scratch_op(0x01C, 0, 2, 16)); // scratch_store_dword v2, v16, off
    w.extend([
        0x7E08_0281, // v_mov_b32 v4, 1 (sp = 1)
        0x7E0A_0280, // v_mov_b32 v5, 0 (hit_mask = 0)
        0x7E0C_0280, // v_mov_b32 v6, 0 (hit_count = 0)
        0x7E0E_0280, // v_mov_b32 v7, 0 (xor_t = 0)
        0x7E10_0280, // v_mov_b32 v8, 0 (nodes_visited = 0)
        0x7E14_0281, // v_mov_b32 v10, 1
        0xBE90_037E, // s_mov_b32 s16, exec_lo
        0xBE94_0395, // s_mov_b32 s20, 21 (max depth: 1 root + 4 boxes + 16 tris)
    ]);

    let loop_top = w.len();
    w.extend([
        0x7DAA_0880, // v_cmpx_ne_u32 0, v4 (mask off finished lanes where sp == 0)
        0x4A08_08C1, // v_add_nc_u32 v4, -1, v4
        0x3616_088F, // v_and_b32 v11, 15, v4
        0x3404_1682, // v_lshlrev_b32 v2, 2, v11
    ]);
    w.extend(scratch_op(0x00C, 16, 2, 0)); // scratch_load_dword v16, v2, off
    w.extend([
        0x4A10_1081, // v_add_nc_u32 v8, 1, v8
        0xF198_9F01,
        0x0003_0C10, // image_bvh_intersect_ray v[12:15], v[16:26], s[12:15] dmask:0xf unorm r128
        0x3606_2087, // v_and_b32 v3, 7, v16
        0x7D86_0684, // v_cmp_le_u32 vcc_lo, 4, v3 (is_box)
        0xBE92_036A, // s_mov_b32 s18, vcc_lo
    ]);

    for r in [15u8, 14, 13, 12] {
        w.extend([
            0x3616_088F, // v_and_b32 v11, 15, v4
            0x3404_1682, // v_lshlrev_b32 v2, 2, v11
        ]);
        w.extend(scratch_op(0x01C, 0, 2, r));
        w.extend([
            0x7D8A_00C1 | (u32::from(r) << 9), // v_cmp_ne_u32 vcc_lo, -1, v[r]
            0x876A_126A,                       // s_and_b32 vcc_lo, vcc_lo, s18
            0x0212_1480,                       // v_cndmask_b32 v9, 0, v10, vcc_lo
            0x4A08_0909,                       // v_add_nc_u32 v4, v9, v4
        ]);
    }

    w.extend([
        0x7D8A_1E80, // v_cmp_ne_u32 vcc_lo, 0, v15 (hit_status != 0)
        0x8A6A_126A, // s_andn2_b32 vcc_lo, vcc_lo, s18
        0x2C12_1C88, // v_lshrrev_b32 v9, 8, v14 (tri_index = tri_id >> 8)
        0x3412_1509, // v_lshlrev_b32 v9, v9, v10 (bit = 1 << tri_index)
        0x0212_1280, // v_cndmask_b32 v9, 0, v9, vcc_lo
        0x380A_0B09, // v_or_b32 v5, v9, v5
        0x0212_1480, // v_cndmask_b32 v9, 0, v10, vcc_lo
        0x4A0C_0D09, // v_add_nc_u32 v6, v9, v6
        0x3A12_1B0C, // v_xor_b32 v9, v12, v13
        0x0212_1280, // v_cndmask_b32 v9, 0, v9, vcc_lo
        0x3A0E_0F09, // v_xor_b32 v7, v9, v7
        0x8094_8114, // s_sub_u32 s20, s20, 1
        0xBF08_8014, // s_cmp_gt_u32 s20, 0
    ]);
    let rel = (loop_top as i32 - (w.len() as i32 + 1)) as u16 as u32;
    w.extend([
        0xBF85_0000 | rel, // s_cbranch_scc1 loop_top
        0xBEFE_0310,       // s_mov_b32 exec_lo, s16
        0x3404_0084,       // v_lshlrev_b32 v2, 4, v0
        0xE078_1000,
        0x7D00_0502, // buffer_store_dwordx4 v[5:8], v2, s[0:3], null offen offset:0
        0xBF81_0000, // s_endpgm
    ]);
    w
}

pub(super) fn run_walk_proof(
    host: &dyn HostGpu,
    spec: BvhSpec,
    sig: RootSignatureId,
    spv_walk: &[u32],
) -> Result<()> {
    use ResourceState::{Common, CopyDest, ShaderResource};

    let bvh_buf = host.create_buffer(&BufferDesc::new(
        WALK_ALLOC_BYTES,
        BufferUsage {
            shader_read: true,
            copy_dest: true,
            ..BufferUsage::NONE
        },
    ))?;
    let raw_va = host.buffer_address(bvh_buf)?;
    let align_pad = (256 - (raw_va & 0xFF)) & 0xFF;
    let bvh_base = raw_va + align_pad;
    ensure!(
        bvh_base & 0xFF == 0,
        "walk BVH base 0x{bvh_base:X} is not 256-byte aligned"
    );

    let (bvh_bytes, mem_map, root_ptr, tri_ptrs) = build_two_level_bvh(bvh_base);
    ensure!(
        align_pad as usize + bvh_bytes.len() <= WALK_ALLOC_BYTES as usize,
        "walk BVH payload exceeds buffer"
    );
    let mut upload_bytes = vec![0x5Au8; WALK_ALLOC_BYTES as usize];
    upload_bytes[align_pad as usize..align_pad as usize + bvh_bytes.len()]
        .copy_from_slice(&bvh_bytes);

    let bvh_up = host.create_buffer(
        &BufferDesc::new(
            WALK_ALLOC_BYTES,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    let mut bmap = host.map_buffer(bvh_up, 0, WALK_ALLOC_BYTES)?;
    bmap.write(0, &upload_bytes)?;
    host.unmap_buffer(bmap);

    let init_list = host.create_command_list(CommandListKind::Compute)?;
    host.begin_command_list(init_list)?;
    host.barriers(init_list, &[Barrier::buffer(bvh_buf, Common, CopyDest)])?;
    host.copy_buffer(
        init_list,
        &BufferCopy::new(BufferRange::new(bvh_up, 0, WALK_ALLOC_BYTES), bvh_buf, 0),
    )?;
    host.barriers(
        init_list,
        &[Barrier::buffer(bvh_buf, CopyDest, ShaderResource)],
    )?;
    host.end_command_list(init_list)?;
    let init_fence = host.create_fence(0)?;
    host.submit(&SubmitDesc::new(&[init_list]).signalling(init_fence, 1))?;
    host.wait_fence(init_fence, 1, Some(DEADLINE_NS))?;

    let pipe_walk = host.create_compute_pipeline(&ComputePipelineDesc::new(
        sig,
        ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(spv_walk), "main"),
    ))?;

    let tsharp = make_tsharp(bvh_base, (WALK_GRANULES - 1) as u64, 0, true, false, 8);
    let walk_rays = build_64_walk_rays();
    let mut ray_words = vec![0u32; LANES as usize * 16];
    for (lane, &ray) in walk_rays.iter().enumerate() {
        let base = lane * 16;
        ray_words[base] = root_ptr as u32;
        ray_words[base + 1] = ray.extent;
        ray_words[base + 2..base + 5].copy_from_slice(&ray.orig);
        ray_words[base + 5..base + 8].copy_from_slice(&ray.dir);
        ray_words[base + 8..base + 11].copy_from_slice(&ray.inv);
    }

    let got = dispatch_and_readback(host, pipe_walk, tsharp, &ray_words, OUT_BYTES_16)?;
    for (lane, &ray) in walk_rays.iter().enumerate() {
        let got_mask = got[lane * 4];
        let got_count = got[lane * 4 + 1];
        let got_xor = got[lane * 4 + 2];
        let got_visited = got[lane * 4 + 3];

        // Direct oracle over all 16 triangles with NO box test and NO stack.
        let mut want_mask = 0u32;
        let mut want_count = 0u32;
        let mut want_xor = 0u32;
        for (i, &tp) in tri_ptrs.iter().enumerate() {
            let r = ref_tri_intersect(spec, &mem_map, tp, ray, tsharp);
            if r[3] == 1 {
                want_mask |= 1u32 << i;
                want_count += 1;
                want_xor ^= r[0] ^ r[1];
            }
        }
        ensure!(
            got_mask == want_mask && got_count == want_count && got_xor == want_xor,
            "walk lane {lane}: got (mask=0x{got_mask:04X}, count={got_count}, xor=0x{got_xor:08X}, visited={got_visited}), expected (mask=0x{want_mask:04X}, count={want_count}, xor=0x{want_xor:08X})"
        );
        ensure!(
            got_visited >= 1,
            "walk lane {lane}: visited count must be >= 1"
        );
    }

    host.wait_idle()?;
    host.destroy_compute_pipeline(pipe_walk);
    host.destroy_command_list(init_list);
    host.destroy_fence(init_fence);
    host.destroy_buffer(bvh_buf);
    host.destroy_buffer(bvh_up);
    Ok(())
}

fn build_two_level_bvh(bvh_base: u64) -> (Vec<u8>, BTreeMap<u64, u32>, u64, [u64; 16]) {
    let mut words = vec![0u32; WALK_GRANULES * 16];

    // 16 synthetic triangles across 4 clusters:
    //   0..4: two shared-edge quads at z=2 and z=4
    //   4..8: four stacked triangles at x in [3, 5] along z = 2, 3, 5, 7
    //   8..12: two tilted coplanar triangles + two back-facing triangles
    //   12..16: RFC 0017 §8.2 tight-box triangle (3,7,47)-(4,7,47)-(3,8,47) +
    //           companion + two lower-y quad triangles
    let tris: [[[f32; 3]; 3]; 16] = [
        [[0.0, 0.0, 2.0], [2.0, 0.0, 2.0], [0.0, 2.0, 2.0]],
        [[2.0, 0.0, 2.0], [2.0, 2.0, 2.0], [0.0, 2.0, 2.0]],
        [[0.0, 0.0, 4.0], [2.0, 0.0, 4.0], [0.0, 2.0, 4.0]],
        [[2.0, 0.0, 4.0], [2.0, 2.0, 4.0], [0.0, 2.0, 4.0]],
        [[3.0, 0.0, 2.0], [5.0, 0.0, 2.0], [3.0, 2.0, 2.0]],
        [[3.0, 0.0, 3.0], [5.0, 0.0, 3.0], [3.0, 2.0, 3.0]],
        [[3.0, 0.0, 5.0], [5.0, 0.0, 5.0], [3.0, 2.0, 5.0]],
        [[3.0, 0.0, 7.0], [5.0, 0.0, 7.0], [3.0, 2.0, 7.0]],
        [[-3.0, 0.0, 2.5], [-1.0, 0.0, 2.8], [-3.0, 2.0, 3.1]],
        [[-1.0, 0.0, 2.8], [-1.0, 2.0, 3.4], [-3.0, 2.0, 3.1]],
        [[-3.0, 0.0, 5.0], [-3.0, 2.0, 5.0], [-1.0, 0.0, 5.0]],
        [[-1.0, 0.0, 5.0], [-3.0, 2.0, 5.0], [-1.0, 2.0, 5.0]],
        [[3.0, 7.0, 47.0], [4.0, 7.0, 47.0], [3.0, 8.0, 47.0]],
        [[3.0, 7.0, 50.0], [4.0, 7.0, 50.0], [3.0, 8.0, 50.0]],
        [[0.0, -3.0, 3.0], [2.0, -3.0, 3.0], [0.0, -1.0, 3.0]],
        [[2.0, -3.0, 3.0], [2.0, -1.0, 3.0], [0.0, -1.0, 3.0]],
    ];
    let tri_aabb = |t: [[f32; 3]; 3]| -> ([f32; 3], [f32; 3]) {
        (
            std::array::from_fn(|a| t[0][a].min(t[1][a]).min(t[2][a])),
            std::array::from_fn(|a| t[0][a].max(t[1][a]).max(t[2][a])),
        )
    };
    let union_aabb = |a: ([f32; 3], [f32; 3]), b: ([f32; 3], [f32; 3])| -> ([f32; 3], [f32; 3]) {
        (
            std::array::from_fn(|k| a.0[k].min(b.0[k])),
            std::array::from_fn(|k| a.1[k].max(b.1[k])),
        )
    };

    let mut tri_ptrs = [0u64; 16];
    let mut tri_aabbs = [([0.0f32; 3], [0.0f32; 3]); 16];
    for (i, &t) in tris.iter().enumerate() {
        let gran = 10 + i;
        let off = gran * 16;
        for (vi, v) in t.iter().enumerate() {
            for (a, &c) in v.iter().enumerate() {
                words[off + vi * 3 + a] = c.to_bits();
            }
        }
        words[off + 15] = ((i as u32) << 8) | 0x09;
        tri_ptrs[i] = (gran as u64) << 3; // tag 0
        tri_aabbs[i] = tri_aabb(t);
    }

    let mut l1_ptrs = [0u32; 4];
    let mut l1_aabbs = [([0.0f32; 3], [0.0f32; 3]); 4];
    for c in 0..4usize {
        let base_t = c * 4;
        let children: [u32; 4] = std::array::from_fn(|k| tri_ptrs[base_t + k] as u32);
        let bounds: [([u32; 3], [u32; 3]); 4] =
            std::array::from_fn(|k| f32_aabb(tri_aabbs[base_t + k].0, tri_aabbs[base_t + k].1));
        l1_ptrs[c] = put_box32(&mut words, 2 + c * 2, children, bounds) as u32;
        let mut u = tri_aabbs[base_t];
        for k in 1..4 {
            u = union_aabb(u, tri_aabbs[base_t + k]);
        }
        l1_aabbs[c] = u;
    }
    let root_ptr = put_box32(
        &mut words,
        0,
        l1_ptrs,
        std::array::from_fn(|c| f32_aabb(l1_aabbs[c].0, l1_aabbs[c].1)),
    );

    let mut mem = BTreeMap::new();
    for (i, &w) in words.iter().enumerate() {
        mem.insert(bvh_base + (i * 4) as u64, w);
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    (bytes, mem, root_ptr, tri_ptrs)
}

fn build_64_walk_rays() -> Vec<Ray> {
    let mut rays = vec![
        // Misses (outside all boxes, behind origin, negative extent, T1 NaN, T2 zero dir)
        Ray::new(100.0, [10.0, 10.0, 0.0], [0.0, 0.0, 1.0]),
        Ray::new(100.0, [0.5, 0.5, 60.0], [0.0, 0.0, 1.0]),
        Ray::new(-1.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
        Ray::new(f32::NAN, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
        Ray::with_inv(10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 0.0], [f32::INFINITY; 3]),
        // Single-triangle & multi-triangle hits across cluster 0..3
        Ray::new(3.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
        Ray::new(10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
        Ray::new(10.0, [1.5, 1.5, 0.0], [0.0, 0.0, 1.0]),
        Ray::new(10.0, [3.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
        Ray::new(4.0, [3.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
        Ray::new(10.0, [-2.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
        Ray::new(10.0, [-1.5, 1.5, 0.0], [0.0, 0.0, 1.0]),
        Ray::new(10.0, [0.5, -2.5, 0.0], [0.0, 0.0, 1.0]),
        Ray::new(10.0, [1.5, -1.5, 0.0], [0.0, 0.0, 1.0]),
        // Shared-edge rays (cluster 0, cluster 2, cluster 3)
        Ray::new(10.0, [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        Ray::new(10.0, [0.5, 1.5, 0.0], [0.0, 0.0, 1.0]),
        Ray::new(10.0, [1.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
        Ray::new(10.0, [-2.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        Ray::new(10.0, [1.0, -2.0, 0.0], [0.0, 0.0, 1.0]),
        // Box slab-plane rays (x = 0, y = 0, x = 2, x = 3, x = -3)
        Ray::new(10.0, [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]),
        Ray::new(10.0, [0.5, 0.0, 0.0], [0.0, 0.0, 1.0]),
        Ray::new(10.0, [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        Ray::new(10.0, [3.0, 0.5, 0.0], [0.0, 0.0, 1.0]),
        Ray::new(10.0, [-3.0, 0.5, 0.0], [0.0, 0.0, 1.0]),
        // RFC 0017 §8.2 tight-box regression pair (must hit tri 12!)
        Ray::new(2.0, [0.0, 0.0, 0.0], [3.0, 7.0, 47.0]),
        Ray::new(2.0, [0.0, 0.0, 0.0], [3.2, 7.2, 47.0]),
        // Infinite extent (+inf) & reverse-direction (-z) back-face traversal
        Ray::new(f32::INFINITY, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
        Ray::new(f32::INFINITY, [3.2, 7.2, 0.0], [0.0, 0.0, 1.0]),
        Ray::new(10.0, [0.5, 0.5, 6.0], [0.0, 0.0, -1.0]),
        Ray::new(10.0, [3.5, 0.5, 8.0], [0.0, 0.0, -1.0]),
        Ray::new(10.0, [-2.0, 1.0, 8.0], [0.0, 0.0, -1.0]),
        Ray::new(10.0, [1.0, -2.0, 6.0], [0.0, 0.0, -1.0]),
    ];

    // Fill remaining 32 lanes with oblique multi-cluster and shared-edge sweep rays.
    let mut k = 0usize;
    while rays.len() < LANES as usize {
        let s = (k as f32 + 0.5) / 32.0;
        let ray = match k % 4 {
            0 => Ray::new(
                20.0,
                [-0.25, -0.25, 0.0],
                [2.0 * s + 0.25, 2.0 * (1.0 - s) + 0.25, 2.0],
            ),
            1 => Ray::new(20.0, [2.5, -0.5, 0.0], [1.0 + s, 1.0 + 0.5 * s, 2.5]),
            2 => Ray::new(20.0, [-3.5, 0.5, 0.0], [1.5 + 0.5 * s, 0.5 * s, 3.0]),
            _ => Ray::new(60.0, [0.0, 0.0, 0.0], [3.0 + 0.3 * s, 7.0 + 0.3 * s, 47.0]),
        };
        rays.push(ray);
        k += 1;
    }
    rays
}
