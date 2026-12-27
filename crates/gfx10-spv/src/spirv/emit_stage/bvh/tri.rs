//! Watertight triangle-node branch of the shared BVH helper (RFC 0017 BV3).
//!
//! Implements the division-free Woop/Benthin/Wald (2013) watertight
//! ray-triangle test over RFC 0017 §5.6 checked `add`/`sub`/`mul` primitives
//! (`NoContraction`, finite-only float operands, zero `OpFDiv`, zero
//! `Float16`, zero RT extensions):
//! - Triangle node tags `0..=3` mapped onto `v0..v4` per RFC 0017 §5.1;
//! - Dominant-axis permutation on `|dir|` keys with `(kx, ky)` swap when
//!   `dir[kz] < 0` so back-face `t_denom` flips sign with no backface culling;
//! - Shear constants formed via `ray_inv_dir[kz]` products (non-dominant
//!   `ray_inv_dir` components are never read);
//! - Rules T1–T3 (mode 0: T1/T2 return four zero words, T3 returns computed
//!   words with `hit_status = 0` on miss; mode 1: any miss including T1/T2
//!   returns `{+Inf, 1.0, 0.0, 0.0}`);
//! - Conditional exact power-of-two XY rescale before degree-2 edge products
//!   when sheared XY magnitudes are tiny (`< 2^-30`) so quantized BLAS
//!   triangles do not underflow while normal/large scales stay bit-exact;
//! - Both return modes behind T# bit 120: mode 0
//!   `{t_num, t_denom, triangle_id, hit_status}` and mode 1
//!   `{t_num, t_denom, I_num, J_num}` swizzled by `I_SRC`/`J_SRC`.

use super::{BVH_BOX_NO_CONTRACTION, BVH_NO_CONTRACTION_COUNT, BvhHelperIds, ResolvedBvhSpec};
use crate::spirv::BvhFloatMode;
use crate::spirv::emit_stage::StageEmit;
use crate::spirv::writer::*;

impl StageEmit<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_bvh_tri_branch(
        &self,
        writer: &mut Writer,
        ids: BvhHelperIds,
        spec: ResolvedBvhSpec,
        tri_entry: u32,
        dispatch_merge: u32,
        node_addr: u32,
        tri_idx: u32,
        tri_mode1: u32,
        extent: u32,
        orig: [u32; 3],
        dir: [u32; 3],
        inv: [u32; 3],
        telem_ctx: Option<((u32, u32), u32)>,
    ) -> (u32, u32) {
        let u32_ty = self.u32_type;
        let ku32 = |v: u32| self.u32_constants[&v];
        let ku64 = |v: u64| self.u64_constants[&v];

        writer.op(OP_LABEL, &[tri_entry]);

        // --- Load vertices (a, b, c) for tag 0..=3 and triangle_id ---
        let v = spec.tri_vertex_offsets;
        let va_off = self.bvh_select4(writer, tri_idx, [v[0], v[1], v[2], v[2]]);
        let vb_off = self.bvh_select4(writer, tri_idx, [v[1], v[3], v[3], v[4]]);
        let vc_off = self.bvh_select4(writer, tri_idx, [v[2], v[2], v[4], v[0]]);

        let va = self.bvh_load_vec3(writer, node_addr, va_off);
        let vb = self.bvh_load_vec3(writer, node_addr, vb_off);
        let vc = self.bvh_load_vec3(writer, node_addr, vc_off);
        let tri_id_addr = self.bvh_u64(
            writer,
            OP_IADD,
            node_addr,
            ku64(u64::from(spec.tri_id_offset)),
        );
        let tri_id_word = self.bvh_phys_load(writer, tri_id_addr);

        // --- Dominant axis kz on |dir| keys (lowest index on tie) ---
        let mut abs_d = [0u32; 3];
        for a in 0..3 {
            let dc = self.bvh_canon(writer, dir[a]);
            abs_d[a] = self.bvh_u32(writer, OP_BITWISE_AND, dc, ku32(0x7FFF_FFFF));
        }
        let y_gt_x = self.bvh_cmp(writer, OP_U_GREATER_THAN, abs_d[1], abs_d[0]);
        let kz01 = self.bvh_sel(writer, u32_ty, y_gt_x, ku32(1), ku32(0));
        let best01 = self.bvh_sel(writer, u32_ty, y_gt_x, abs_d[1], abs_d[0]);
        let z_gt_01 = self.bvh_cmp(writer, OP_U_GREATER_THAN, abs_d[2], best01);
        let kz = self.bvh_sel(writer, u32_ty, z_gt_01, ku32(2), kz01);

        let kz_is0 = self.bvh_cmp(writer, OP_I_EQUAL, kz, ku32(0));
        let kz_is1 = self.bvh_cmp(writer, OP_I_EQUAL, kz, ku32(1));
        let kx_12 = self.bvh_sel(writer, u32_ty, kz_is1, ku32(2), ku32(0));
        let kx_base = self.bvh_sel(writer, u32_ty, kz_is0, ku32(1), kx_12);
        let ky_12 = self.bvh_sel(writer, u32_ty, kz_is1, ku32(0), ku32(1));
        let ky_base = self.bvh_sel(writer, u32_ty, kz_is0, ku32(2), ky_12);

        let dz = self.bvh_select3(writer, kz, dir);
        let inv_z = self.bvh_select3(writer, kz, inv);
        let dz_c = self.bvh_canon(writer, dz);
        let dz_sign = self.bvh_u32(writer, OP_BITWISE_AND, dz_c, ku32(0x8000_0000));
        let dz_neg = self.bvh_cmp(writer, OP_I_NOT_EQUAL, dz_sign, ku32(0));
        let kx = self.bvh_sel(writer, u32_ty, dz_neg, ky_base, kx_base);
        let ky = self.bvh_sel(writer, u32_ty, dz_neg, kx_base, ky_base);

        // --- Input guards T1 (NaN) and T2 (Inf / zero dominant dir or inv) ---
        let mut t12_bad = self.bvh_is_nan(writer, extent);
        for val in orig.into_iter().chain(dir).chain(va).chain(vb).chain(vc) {
            let non_fin = self.bvh_is_non_finite(writer, val);
            t12_bad = self.bvh_bool(writer, OP_LOGICAL_OR, t12_bad, non_fin);
        }
        let dz_zero = self.bvh_is_zero(writer, dz);
        let inv_z_non_fin = self.bvh_is_non_finite(writer, inv_z);
        let inv_z_zero = self.bvh_is_zero(writer, inv_z);
        let dom_bad0 = self.bvh_bool(writer, OP_LOGICAL_OR, dz_zero, inv_z_non_fin);
        let dom_bad = self.bvh_bool(writer, OP_LOGICAL_OR, dom_bad0, inv_z_zero);
        t12_bad = self.bvh_bool(writer, OP_LOGICAL_OR, t12_bad, dom_bad);

        // --- Permute ray and vertices into (kx, ky, kz) ---
        let dx = self.bvh_select3(writer, kx, dir);
        let dy = self.bvh_select3(writer, ky, dir);
        let o_p = self.bvh_permute3(writer, kx, ky, kz, orig);
        let va_p = self.bvh_permute3(writer, kx, ky, kz, va);
        let vb_p = self.bvh_permute3(writer, kx, ky, kz, vb);
        let vc_p = self.bvh_permute3(writer, kx, ky, kz, vc);

        // --- Division-free Woop/Benthin/Wald chain over §5.6 checked ops ---
        let mut nc = BVH_BOX_NO_CONTRACTION;
        let mut next_nc = || {
            let id = ids.no_contraction[nc];
            nc += 1;
            id
        };

        // Shear constants: Sx = dx * inv_z, Sy = dy * inv_z, Sz = inv_z.
        let sx = self.bvh_fmul(writer, dx, inv_z, next_nc());
        let sy = self.bvh_fmul(writer, dy, inv_z, next_nc());

        // Translate and shear the three vertices.
        let a_s = self.bvh_translate_shear(writer, va_p, o_p, sx, sy, inv_z, &mut next_nc);
        let b_s = self.bvh_translate_shear(writer, vb_p, o_p, sx, sy, inv_z, &mut next_nc);
        let c_s = self.bvh_translate_shear(writer, vc_p, o_p, sx, sy, inv_z, &mut next_nc);

        // Rescale sheared XY coordinates by a shared exact power of two
        // S = 2^(127 - exp_m) when all six XY magnitudes are tiny
        // (0 < exp_m < 97, i.e. 2^-126 <= max(|x|, |y|) < 2^-30) so degree-2
        // edge products do not underflow to zero (e.g. 2^-113 quantized BLAS).
        // Scaling XY by 2^k scales U, V, W, t_denom, and t_num uniformly by
        // 2^(2k), leaving ratios, signs, watertightness, and distance tests
        // invariant while keeping normal/large scales (exp_m >= 97) bit-exact.
        let xy_exp = |writer: &mut Writer, val: u32| -> u32 {
            let masked = self.bvh_u32(writer, OP_BITWISE_AND, val, ku32(0x7F80_0000));
            self.bvh_u32(writer, OP_SHIFT_RIGHT_LOGICAL, masked, ku32(23))
        };
        let e_ax = xy_exp(writer, a_s[0]);
        let e_ay = xy_exp(writer, a_s[1]);
        let e_bx = xy_exp(writer, b_s[0]);
        let e_by = xy_exp(writer, b_s[1]);
        let e_cx = xy_exp(writer, c_s[0]);
        let e_cy = xy_exp(writer, c_s[1]);
        let em0 = self.bvh_umax(writer, e_ax, e_ay);
        let em1 = self.bvh_umax(writer, e_bx, e_by);
        let em2 = self.bvh_umax(writer, e_cx, e_cy);
        let em01 = self.bvh_umax(writer, em0, em1);
        let exp_m = self.bvh_umax(writer, em01, em2);

        let em_gt0 = self.bvh_cmp(writer, OP_U_GREATER_THAN, exp_m, ku32(0));
        let em_lt97 = self.bvh_cmp(writer, OP_U_LESS_THAN, exp_m, ku32(97));
        let need_scale = self.bvh_bool(writer, OP_LOGICAL_AND, em_gt0, em_lt97);
        let shift = self.bvh_u32(writer, OP_I_SUB, ku32(127), exp_m);
        let shift_bits = self.bvh_u32(writer, OP_SHIFT_LEFT_LOGICAL, shift, ku32(23));
        let scale_xy = |writer: &mut Writer, val: u32, val_exp: u32| -> u32 {
            let is_nz = self.bvh_cmp(writer, OP_I_NOT_EQUAL, val_exp, ku32(0));
            let do_shift = self.bvh_bool(writer, OP_LOGICAL_AND, need_scale, is_nz);
            let shifted = self.bvh_u32(writer, OP_IADD, val, shift_bits);
            self.bvh_sel(writer, u32_ty, do_shift, shifted, val)
        };
        let a_x = scale_xy(writer, a_s[0], e_ax);
        let a_y = scale_xy(writer, a_s[1], e_ay);
        let b_x = scale_xy(writer, b_s[0], e_bx);
        let b_y = scale_xy(writer, b_s[1], e_by);
        let c_x = scale_xy(writer, c_s[0], e_cx);
        let c_y = scale_xy(writer, c_s[1], e_cy);

        // Edge functions U (weight of v0), V (weight of v1), W (weight of v2).
        let u_p0 = self.bvh_fmul(writer, b_x, c_y, next_nc());
        let u_p1 = self.bvh_fmul(writer, b_y, c_x, next_nc());
        let u_val = self.bvh_fsub(writer, u_p0, u_p1, next_nc());

        let v_p0 = self.bvh_fmul(writer, c_x, a_y, next_nc());
        let v_p1 = self.bvh_fmul(writer, c_y, a_x, next_nc());
        let v_val = self.bvh_fsub(writer, v_p0, v_p1, next_nc());

        let w_p0 = self.bvh_fmul(writer, a_x, b_y, next_nc());
        let w_p1 = self.bvh_fmul(writer, a_y, b_x, next_nc());
        let w_val = self.bvh_fsub(writer, w_p0, w_p1, next_nc());

        // Denominator t_denom = (U + V) + W.
        let uv_sum = self.bvh_fadd(writer, u_val, v_val, next_nc());
        let t_denom_raw = self.bvh_fadd(writer, uv_sum, w_val, next_nc());

        // Scaled hit distance t_num = (U * Az' + V * Bz') + W * Cz'.
        let t_p0 = self.bvh_fmul(writer, u_val, a_s[2], next_nc());
        let t_p1 = self.bvh_fmul(writer, v_val, b_s[2], next_nc());
        let t_p2 = self.bvh_fmul(writer, w_val, c_s[2], next_nc());
        let t_s01 = self.bvh_fadd(writer, t_p0, t_p1, next_nc());
        let t_num_raw = self.bvh_fadd(writer, t_s01, t_p2, next_nc());

        // Under NativeFloatPreserve, canonicalize -0/subnormals/NaN on the
        // five final triangle scalars before sign/zero/distance checks so
        // watertightness and miss outputs stay deterministic across GPUs.
        let (u_val, v_val, w_val, t_denom, t_num) =
            if self.bvh_float_mode == BvhFloatMode::NativeFloatPreserve {
                (
                    self.bvh_native_post(writer, u_val),
                    self.bvh_native_post(writer, v_val),
                    self.bvh_native_post(writer, w_val),
                    self.bvh_native_post(writer, t_denom_raw),
                    self.bvh_native_post(writer, t_num_raw),
                )
            } else {
                (u_val, v_val, w_val, t_denom_raw, t_num_raw)
            };

        // Distance upper bound max_t_num = extent * |t_denom|.
        let ext_canon = self.bvh_canon(writer, extent);
        let abs_t_denom = self.bvh_u32(writer, OP_BITWISE_AND, t_denom, ku32(0x7FFF_FFFF));
        let max_t_num_raw = self.bvh_fmul(writer, ext_canon, abs_t_denom, next_nc());
        let max_t_num = if self.bvh_float_mode == BvhFloatMode::NativeFloatPreserve {
            self.bvh_canon(writer, max_t_num_raw)
        } else {
            max_t_num_raw
        };
        debug_assert_eq!(nc, BVH_NO_CONTRACTION_COUNT);

        // --- T3 decision predicates (all integer/key operations) ---
        let max_t_nan = self.bvh_is_nan(writer, max_t_num);
        let mut all_fin = self.bvh_not(writer, max_t_nan);
        for val in [u_val, v_val, w_val, t_denom, t_num] {
            let non_fin = self.bvh_is_non_finite(writer, val);
            let fin = self.bvh_not(writer, non_fin);
            all_fin = self.bvh_bool(writer, OP_LOGICAL_AND, all_fin, fin);
        }

        let (u_ge0, u_le0) = self.bvh_sign_bounds(writer, u_val);
        let (v_ge0, v_le0) = self.bvh_sign_bounds(writer, v_val);
        let (w_ge0, w_le0) = self.bvh_sign_bounds(writer, w_val);
        let ge01 = self.bvh_bool(writer, OP_LOGICAL_AND, u_ge0, v_ge0);
        let all_ge0 = self.bvh_bool(writer, OP_LOGICAL_AND, ge01, w_ge0);
        let le01 = self.bvh_bool(writer, OP_LOGICAL_AND, u_le0, v_le0);
        let all_le0 = self.bvh_bool(writer, OP_LOGICAL_AND, le01, w_le0);
        let edges_ok = self.bvh_bool(writer, OP_LOGICAL_OR, all_ge0, all_le0);

        let denom_nz = self.bvh_cmp(writer, OP_I_NOT_EQUAL, t_denom, ku32(0));
        let t_num_zero = self.bvh_cmp(writer, OP_I_EQUAL, t_num, ku32(0));
        let t_num_sign = self.bvh_u32(writer, OP_BITWISE_AND, t_num, ku32(0x8000_0000));
        let t_denom_sign = self.bvh_u32(writer, OP_BITWISE_AND, t_denom, ku32(0x8000_0000));
        let same_sign = self.bvh_cmp(writer, OP_I_EQUAL, t_num_sign, t_denom_sign);
        let t_sign_ok = self.bvh_bool(writer, OP_LOGICAL_OR, t_num_zero, same_sign);

        let ext_sign = self.bvh_u32(writer, OP_BITWISE_AND, ext_canon, ku32(0x8000_0000));
        let ext_nonneg = self.bvh_cmp(writer, OP_I_EQUAL, ext_sign, ku32(0));
        let abs_t_num = self.bvh_u32(writer, OP_BITWISE_AND, t_num, ku32(0x7FFF_FFFF));
        let k_abs_t = self.bvh_key(writer, abs_t_num);
        let k_max_t = self.bvh_key(writer, max_t_num);
        let dist_ok = self.bvh_cmp(writer, OP_U_LESS_THAN_EQUAL, k_abs_t, k_max_t);

        let not_t12 = self.bvh_not(writer, t12_bad);
        let h0 = self.bvh_bool(writer, OP_LOGICAL_AND, not_t12, all_fin);
        let h1 = self.bvh_bool(writer, OP_LOGICAL_AND, h0, edges_ok);
        let h2 = self.bvh_bool(writer, OP_LOGICAL_AND, h1, denom_nz);
        let h3 = self.bvh_bool(writer, OP_LOGICAL_AND, h2, t_sign_ok);
        let h4 = self.bvh_bool(writer, OP_LOGICAL_AND, h3, ext_nonneg);
        let hit = self.bvh_bool(writer, OP_LOGICAL_AND, h4, dist_ok);
        if let Some(((add_fn, bda), ok)) = telem_ctx {
            self.bvh_telem_inc(writer, add_fn, bda, ku64(8), ok);
            let tri_hit_ok = self.bvh_bool(writer, OP_LOGICAL_AND, ok, hit);
            self.bvh_telem_inc(writer, add_fn, bda, ku64(12), tri_hit_ok);
            let denom_zero = self.bvh_not(writer, denom_nz);
            let tri_bad_or_degen = self.bvh_bool(writer, OP_LOGICAL_OR, t12_bad, denom_zero);
            let tri_bad_ok = self.bvh_bool(writer, OP_LOGICAL_AND, ok, tri_bad_or_degen);
            self.bvh_telem_inc(writer, add_fn, bda, ku64(24), tri_bad_ok);
        }
        let hit_u32 = self.bvh_sel(writer, u32_ty, hit, ku32(1), ku32(0));

        // --- Return mode 0 vs mode 1 (T# bit 120) with I_SRC/J_SRC swizzle ---
        let byte_shift = self.bvh_u32(writer, OP_SHIFT_LEFT_LOGICAL, tri_idx, ku32(3));
        let id_shifted = self.bvh_u32(writer, OP_SHIFT_RIGHT_LOGICAL, tri_id_word, byte_shift);
        let i_src = self.bvh_u32(writer, OP_BITWISE_AND, id_shifted, ku32(3));
        let j_sh = self.bvh_u32(writer, OP_SHIFT_RIGHT_LOGICAL, id_shifted, ku32(2));
        let j_src = self.bvh_u32(writer, OP_BITWISE_AND, j_sh, ku32(3));
        let out_i = self.bvh_select4_ids(writer, i_src, [u_val, v_val, w_val, ku32(0)]);
        let out_j = self.bvh_select4_ids(writer, j_src, [u_val, v_val, w_val, ku32(0)]);

        let not_hit = self.bvh_not(writer, hit);
        let mode1_miss = self.bvh_bool(writer, OP_LOGICAL_AND, tri_mode1, not_hit);
        let m0_w0 = self.bvh_sel(writer, u32_ty, t12_bad, ku32(0), t_num);
        let m0_w1 = self.bvh_sel(writer, u32_ty, t12_bad, ku32(0), t_denom);
        let m_w2 = self.bvh_sel(writer, u32_ty, tri_mode1, out_i, tri_id_word);
        let m_w3 = self.bvh_sel(writer, u32_ty, tri_mode1, out_j, hit_u32);
        let m0_w2 = self.bvh_sel(writer, u32_ty, t12_bad, ku32(0), m_w2);
        let m0_w3 = self.bvh_sel(writer, u32_ty, t12_bad, ku32(0), m_w3);

        // Per RDNA2 ISA mode-1 contract, shaders test `0.0 <= t_num / t_denom < extent`
        // without checking barycentrics; on any miss (including T1/T2), return
        // `{+Inf, 1.0, 0.0, 0.0}` so `t_num / t_denom = +Inf` fails the range test.
        let w0 = self.bvh_sel(writer, u32_ty, mode1_miss, ku32(0x7F80_0000), m0_w0);
        let w1 = self.bvh_sel(writer, u32_ty, mode1_miss, ku32(0x3F80_0000), m0_w1);
        let w2 = self.bvh_sel(writer, u32_ty, mode1_miss, ku32(0), m0_w2);
        let w3 = self.bvh_sel(writer, u32_ty, mode1_miss, ku32(0), m0_w3);

        let tri_res = writer.id();
        writer.op(
            OP_COMPOSITE_CONSTRUCT,
            &[ids.result_struct, tri_res, w0, w1, w2, w3],
        );
        writer.op(OP_BRANCH, &[dispatch_merge]);
        (tri_res, tri_entry)
    }

    fn bvh_load_vec3(&self, writer: &mut Writer, node_addr: u32, off_u32: u32) -> [u32; 3] {
        let ku64 = |v: u64| self.u64_constants[&v];
        let off64 = self.bvh_u64_from_u32(writer, off_u32);
        let base = self.bvh_u64(writer, OP_IADD, node_addr, off64);
        let a1 = self.bvh_u64(writer, OP_IADD, base, ku64(4));
        let a2 = self.bvh_u64(writer, OP_IADD, base, ku64(8));
        [
            self.bvh_phys_load(writer, base),
            self.bvh_phys_load(writer, a1),
            self.bvh_phys_load(writer, a2),
        ]
    }

    fn bvh_select3(&self, writer: &mut Writer, idx: u32, vals: [u32; 3]) -> u32 {
        let ku32 = |v: u32| self.u32_constants[&v];
        let is0 = self.bvh_cmp(writer, OP_I_EQUAL, idx, ku32(0));
        let is1 = self.bvh_cmp(writer, OP_I_EQUAL, idx, ku32(1));
        let s12 = self.bvh_sel(writer, self.u32_type, is1, vals[1], vals[2]);
        self.bvh_sel(writer, self.u32_type, is0, vals[0], s12)
    }

    fn bvh_select4_ids(&self, writer: &mut Writer, idx: u32, vals: [u32; 4]) -> u32 {
        let ku32 = |v: u32| self.u32_constants[&v];
        let is0 = self.bvh_cmp(writer, OP_I_EQUAL, idx, ku32(0));
        let is2 = self.bvh_cmp(writer, OP_I_EQUAL, idx, ku32(2));
        let lt2 = self.bvh_cmp(writer, OP_U_LESS_THAN, idx, ku32(2));
        let s01 = self.bvh_sel(writer, self.u32_type, is0, vals[0], vals[1]);
        let s23 = self.bvh_sel(writer, self.u32_type, is2, vals[2], vals[3]);
        self.bvh_sel(writer, self.u32_type, lt2, s01, s23)
    }

    fn bvh_permute3(
        &self,
        writer: &mut Writer,
        kx: u32,
        ky: u32,
        kz: u32,
        v: [u32; 3],
    ) -> [u32; 3] {
        [
            self.bvh_select3(writer, kx, v),
            self.bvh_select3(writer, ky, v),
            self.bvh_select3(writer, kz, v),
        ]
    }

    fn bvh_is_non_finite(&self, writer: &mut Writer, x: u32) -> u32 {
        let ku32 = |v: u32| self.u32_constants[&v];
        let abs = self.bvh_u32(writer, OP_BITWISE_AND, x, ku32(0x7FFF_FFFF));
        self.bvh_cmp(writer, OP_U_GREATER_THAN_EQUAL, abs, ku32(0x7F80_0000))
    }

    fn bvh_is_zero(&self, writer: &mut Writer, x: u32) -> u32 {
        let ku32 = |v: u32| self.u32_constants[&v];
        let exp = self.bvh_u32(writer, OP_BITWISE_AND, x, ku32(0x7F80_0000));
        self.bvh_cmp(writer, OP_I_EQUAL, exp, ku32(0))
    }

    fn bvh_sign_bounds(&self, writer: &mut Writer, x: u32) -> (u32, u32) {
        let ku32 = |v: u32| self.u32_constants[&v];
        let sign = self.bvh_u32(writer, OP_BITWISE_AND, x, ku32(0x8000_0000));
        let is_neg = self.bvh_cmp(writer, OP_I_NOT_EQUAL, sign, ku32(0));
        let is_zero = self.bvh_cmp(writer, OP_I_EQUAL, x, ku32(0));
        let ge0 = self.bvh_not(writer, is_neg);
        let le0 = self.bvh_bool(writer, OP_LOGICAL_OR, is_neg, is_zero);
        (ge0, le0)
    }

    #[allow(clippy::too_many_arguments)]
    fn bvh_translate_shear(
        &self,
        writer: &mut Writer,
        v: [u32; 3],
        o: [u32; 3],
        sx: u32,
        sy: u32,
        inv_z: u32,
        next_nc: &mut impl FnMut() -> u32,
    ) -> [u32; 3] {
        let tx = self.bvh_fsub(writer, v[0], o[0], next_nc());
        let ty = self.bvh_fsub(writer, v[1], o[1], next_nc());
        let tz = self.bvh_fsub(writer, v[2], o[2], next_nc());
        let sx_z = self.bvh_fmul(writer, sx, tz, next_nc());
        let x_s = self.bvh_fsub(writer, tx, sx_z, next_nc());
        let sy_z = self.bvh_fmul(writer, sy, tz, next_nc());
        let y_s = self.bvh_fsub(writer, ty, sy_z, next_nc());
        let z_s = self.bvh_fmul(writer, inv_z, tz, next_nc());
        [x_s, y_s, z_s]
    }
}
