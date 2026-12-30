//! Out-of-line `DontInline` SPIR-V software BVH helper (RFC 0017 BV2/BV3).
//!
//! Emits exactly one `DontInline` helper function per module implementing:
//! - T# decode (`base_40 << 8`, `box_growing_amount`, `box_sorting_enable`,
//!   `size_42`, `triangle_return_mode`, `type == 8`);
//! - Explicit control-flow `Size` + 48-bit VA + node-type + `active` guard
//!   before any `PhysicalStorageBuffer64` load (zero loads on OOB, inactive
//!   lanes, wrong descriptor type, a node address of 0, or out-of-scope user
//!   nodes `6`/`7`);
//! - Checked `add` / `sub` / `mul` primitives (RFC 0017 §5.6) decorated
//!   `NoContraction` with integer operand guards so no float op ever sees or
//!   produces NaN, Inf, or overflow;
//! - `box16` (64 B packed f16 bounds widened via exact integer `half_to_f32`)
//!   and `box32` (128 B f32 bounds) 4-child slab intersection with R1–R5,
//!   `[+0, extent]` clipping, `g + A` key-space growth, and a 5-comparator
//!   stable `(key, index)` sorting network;
//! - Triangle nodes (`0..=3`, 64 B) delegated to [`super::tri`].

use super::sample::BvhSampleArgs;
use super::{
    BvhCallIds, BvhHelperIds, BvhVaHookIds, GLSL_F_MAX, GLSL_F_MIN, GLSL_UNPACK_HALF_2X16,
    ResolvedBvhSpec, box_uses_vec4_loads,
};
use crate::ShaderError;
use crate::spirv::emit_stage::StageEmit;
use crate::spirv::writer::*;
use crate::spirv::{BvhAddressMode, BvhFloatMode, HelperClass};

const GLSL_U_MAX: u32 = 41;

struct F32Class {
    exp: u32,
    sign: u32,
    is_nan: u32,
    is_inf: u32,
    is_zero: u32,
}

impl StageEmit<'_> {
    /// Emit the opt-in `DontInline` hook function
    /// `gantry_bvh_translate_va(guest_va: u64, byte_len: u32) -> u64`
    /// (`BvhAddressMode::GuestVaHook`).
    ///
    /// Default clean-room body returns `guest_va` when non-zero and
    /// `[guest_va, guest_va + byte_len]` stays non-empty and within 48-bit
    /// canonical range (`<= 2^48`), or `0` on out-of-range/overflow.
    pub(in crate::spirv::emit_stage) fn emit_bvh_va_hook(
        &self,
        writer: &mut Writer,
        hook: BvhVaHookIds,
    ) {
        let ku64 = |v: u64| self.u64_constants[&v];
        writer.op(
            OP_FUNCTION,
            &[
                self.u64_type,
                hook.function,
                // Always DontInline under every policy: downstream callers replace by name.
                self.helper_fn_control(HelperClass::NamedHook),
                hook.function_type,
            ],
        );
        let guest_va = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.u64_type, guest_va]);
        let byte_len = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[self.u32_type, byte_len]);
        let entry = writer.id();
        writer.op(OP_LABEL, &[entry]);

        let len64 = self.bvh_u64_from_u32(writer, byte_len);
        let end_va = self.bvh_u64(writer, OP_IADD, guest_va, len64);
        let va_nz = self.bvh_cmp(writer, OP_I_NOT_EQUAL, guest_va, ku64(0));
        let len_nz = self.bvh_cmp(writer, OP_I_NOT_EQUAL, len64, ku64(0));
        let no_wrap = self.bvh_cmp(writer, OP_U_GREATER_THAN_EQUAL, end_va, guest_va);
        let under_va48 = self.bvh_cmp(writer, OP_U_LESS_THAN_EQUAL, end_va, ku64(1u64 << 48));
        let ok0 = self.bvh_bool(writer, OP_LOGICAL_AND, va_nz, len_nz);
        let ok1 = self.bvh_bool(writer, OP_LOGICAL_AND, no_wrap, under_va48);
        let valid = self.bvh_bool(writer, OP_LOGICAL_AND, ok0, ok1);
        let res = self.bvh_sel(writer, self.u64_type, valid, guest_va, ku64(0));
        writer.op(OP_RETURN_VALUE, &[res]);
        writer.op(OP_FUNCTION_END, &[]);
    }

    pub(in crate::spirv::emit_stage) fn emit_bvh_helper(
        &self,
        writer: &mut Writer,
        ids: BvhHelperIds,
        spec: ResolvedBvhSpec,
    ) -> Result<(), ShaderError> {
        let (u32_ty, u64_ty, bool_ty) = (self.u32_type, self.u64_type, self.bool_type);
        let ku32 = |v: u32| self.u32_constants[&v];
        let ku64 = |v: u64| self.u64_constants[&v];

        writer.op(
            OP_FUNCTION,
            &[
                ids.result_struct,
                ids.function,
                self.helper_fn_control(HelperClass::Heavy),
                ids.function_type,
            ],
        );
        let param = |w: &mut Writer, ty: u32| {
            let id = w.id();
            w.op(OP_FUNCTION_PARAMETER, &[ty, id]);
            id
        };
        let ptr = param(writer, u64_ty);
        let extent = param(writer, u32_ty);
        let orig = [
            param(writer, u32_ty),
            param(writer, u32_ty),
            param(writer, u32_ty),
        ];
        let dir = [
            param(writer, u32_ty),
            param(writer, u32_ty),
            param(writer, u32_ty),
        ];
        let inv = [
            param(writer, u32_ty),
            param(writer, u32_ty),
            param(writer, u32_ty),
        ];
        let (t0, t1, t2, t3) = (
            param(writer, u32_ty),
            param(writer, u32_ty),
            param(writer, u32_ty),
            param(writer, u32_ty),
        );
        let active = param(writer, bool_ty);
        let telem = ids
            .telem_add_fn
            .map(|add_fn| (add_fn, param(writer, u64_ty)));
        let samples = ids.samples.map(|samples| (samples, param(writer, u32_ty)));

        let (entry, valid_dispatch, box_prep, tri_entry, dispatch_merge, invalid_blk, fn_merge) = (
            writer.id(),
            writer.id(),
            writer.id(),
            writer.id(),
            writer.id(),
            writer.id(),
            writer.id(),
        );
        // Preserve the exact pre-entry label reservation order for
        // CheckedPortable so its emitted SPIR-V stays byte-identical.
        let checked_box_labels =
            (self.bvh_float_mode == BvhFloatMode::CheckedPortable).then(|| {
                (
                    writer.id(),
                    writer.id(),
                    writer.id(),
                    writer.id(),
                    writer.id(),
                    writer.id(),
                    writer.id(),
                    writer.id(),
                    writer.id(),
                    writer.id(),
                )
            });

        // --- Entry: T# decode, pointer type/bounds/48-bit VA guard ---
        writer.op(OP_LABEL, &[entry]);
        let telem_ctx = telem.map(|(add_fn, bda)| {
            let nz = self.bvh_cmp(writer, OP_I_NOT_EQUAL, bda, ku64(0));
            let ok = self.bvh_bool(writer, OP_LOGICAL_AND, nz, active);
            ((add_fn, bda), ok)
        });

        let t3_type = self.bvh_u32(writer, OP_SHIFT_RIGHT_LOGICAL, t3, ku32(28));
        let type_ok = self.bvh_cmp(writer, OP_I_EQUAL, t3_type, ku32(8));

        let t1_hi8 = self.bvh_u32(writer, OP_BITWISE_AND, t1, ku32(0xFF));
        let base_lo = self.bvh_u64_from_u32(writer, t0);
        let base_hi = self.bvh_u64_from_u32(writer, t1_hi8);
        let base_hi_sh = self.bvh_u64(writer, OP_SHIFT_LEFT_LOGICAL, base_hi, ku64(32));
        let base_40 = self.bvh_u64(writer, OP_BITWISE_OR, base_lo, base_hi_sh);
        let base_addr = self.bvh_u64(writer, OP_SHIFT_LEFT_LOGICAL, base_40, ku64(8));

        let t1_sh23 = self.bvh_u32(writer, OP_SHIFT_RIGHT_LOGICAL, t1, ku32(23));
        let grow = self.bvh_u32(writer, OP_BITWISE_AND, t1_sh23, ku32(0xFF));
        let sort_bit = self.bvh_u32(writer, OP_SHIFT_RIGHT_LOGICAL, t1, ku32(31));
        let sort_enable = self.bvh_cmp(writer, OP_I_NOT_EQUAL, sort_bit, ku32(0));

        let t3_hi10 = self.bvh_u32(writer, OP_BITWISE_AND, t3, ku32(0x3FF));
        let size_lo = self.bvh_u64_from_u32(writer, t2);
        let size_hi = self.bvh_u64_from_u32(writer, t3_hi10);
        let size_hi_sh = self.bvh_u64(writer, OP_SHIFT_LEFT_LOGICAL, size_hi, ku64(32));
        let size_42 = self.bvh_u64(writer, OP_BITWISE_OR, size_lo, size_hi_sh);
        let tri_mode_sh = self.bvh_u32(writer, OP_SHIFT_RIGHT_LOGICAL, t3, ku32(24));
        let tri_mode_bit = self.bvh_u32(writer, OP_BITWISE_AND, tri_mode_sh, ku32(1));
        let tri_mode1 = self.bvh_cmp(writer, OP_I_NOT_EQUAL, tri_mode_bit, ku32(0));

        let ptr_lo = writer.id();
        writer.op(OP_U_CONVERT, &[u32_ty, ptr_lo, ptr]);
        let ptr_shifted = if spec.type_shift == 0 {
            ptr_lo
        } else {
            self.bvh_u32(
                writer,
                OP_SHIFT_RIGHT_LOGICAL,
                ptr_lo,
                ku32(u32::from(spec.type_shift)),
            )
        };
        let node_type = self.bvh_u32(writer, OP_BITWISE_AND, ptr_shifted, ku32(spec.type_mask));
        let is_box16 = self.bvh_cmp(writer, OP_I_EQUAL, node_type, ku32(spec.box16_node_type));
        let is_box32 = self.bvh_cmp(writer, OP_I_EQUAL, node_type, ku32(spec.box32_node_type));
        let is_box = self.bvh_bool(writer, OP_LOGICAL_OR, is_box16, is_box32);
        let tri_idx = if spec.tri_node_type == 0 {
            node_type
        } else {
            self.bvh_u32(writer, OP_I_SUB, node_type, ku32(spec.tri_node_type))
        };
        let is_tri = self.bvh_cmp(writer, OP_U_LESS_THAN, tri_idx, ku32(4));
        let is_known = self.bvh_bool(writer, OP_LOGICAL_OR, is_box, is_tri);

        let gran_idx = self.bvh_u64(
            writer,
            OP_SHIFT_RIGHT_LOGICAL,
            ptr,
            ku64(u64::from(spec.index_shift)),
        );
        let b16_or_tri_gran = self.bvh_sel(
            writer,
            u64_ty,
            is_box16,
            ku64(u64::from(spec.box16_granules - 1)),
            ku64(u64::from(spec.tri_granules - 1)),
        );
        let extra_gran = self.bvh_sel(
            writer,
            u64_ty,
            is_box32,
            ku64(u64::from(spec.box32_granules - 1)),
            b16_or_tri_gran,
        );
        let last_idx = self.bvh_u64(writer, OP_IADD, gran_idx, extra_gran);
        let no_idx_wrap = self.bvh_cmp(writer, OP_U_GREATER_THAN_EQUAL, last_idx, gran_idx);
        let within_size = self.bvh_cmp(writer, OP_U_LESS_THAN_EQUAL, last_idx, size_42);
        let in_size = self.bvh_bool(writer, OP_LOGICAL_AND, no_idx_wrap, within_size);

        let byte_off = self.bvh_u64(
            writer,
            OP_SHIFT_LEFT_LOGICAL,
            gran_idx,
            ku64(u64::from(spec.granule_shift)),
        );
        let node_addr = if spec.pointer_base_relative {
            self.bvh_u64(writer, OP_IADD, base_addr, byte_off)
        } else {
            byte_off
        };
        let b16_or_tri_bytes = self.bvh_sel(
            writer,
            u64_ty,
            is_box16,
            ku64(u64::from(spec.box16_size)),
            ku64(u64::from(spec.tri_size)),
        );
        let node_bytes = self.bvh_sel(
            writer,
            u64_ty,
            is_box32,
            ku64(u64::from(spec.box32_size)),
            b16_or_tri_bytes,
        );
        let end_addr = self.bvh_u64(writer, OP_IADD, node_addr, node_bytes);
        let no_base_wrap = if spec.pointer_base_relative {
            self.bvh_cmp(writer, OP_U_GREATER_THAN_EQUAL, node_addr, base_addr)
        } else {
            self.true_id
        };
        let no_end_wrap = self.bvh_cmp(writer, OP_U_GREATER_THAN_EQUAL, end_addr, node_addr);
        let under_va48 = self.bvh_cmp(writer, OP_U_LESS_THAN_EQUAL, end_addr, ku64(1u64 << 48));
        let wrap_ok = self.bvh_bool(writer, OP_LOGICAL_AND, no_base_wrap, no_end_wrap);
        let in_width = self.bvh_bool(writer, OP_LOGICAL_AND, wrap_ok, under_va48);
        // No node lives at address 0. The descriptor's base is not what is
        // tested: a base of 0 is how a 64-bit pointer addresses a node
        // absolutely (RFC 0017 section 5.2).
        let bound = self.bvh_cmp(writer, OP_I_NOT_EQUAL, node_addr, ku64(0));
        let in_va48 = self.bvh_bool(writer, OP_LOGICAL_AND, in_width, bound);

        let g0 = self.bvh_bool(writer, OP_LOGICAL_AND, active, type_ok);
        let g1 = self.bvh_bool(writer, OP_LOGICAL_AND, g0, is_known);
        let g2 = self.bvh_bool(writer, OP_LOGICAL_AND, g1, in_size);
        let valid_node = self.bvh_bool(writer, OP_LOGICAL_AND, g2, in_va48);
        // Past a call limit a test is refused like a bad pointer, but it is
        // not counted as an invalid node.
        let (valid_node, invalid_ctx) = match ids.calls {
            None => (valid_node, telem_ctx),
            Some(calls) => self.emit_bvh_call_limit(writer, calls, active, valid_node, telem_ctx),
        };

        let va_hook_blocks = ids
            .va_hook
            .map(|hook| (hook, writer.id(), writer.id(), writer.id()));
        let valid_entry = va_hook_blocks.map_or(valid_dispatch, |(_, tb, _, _)| tb);
        let post_dispatch_target = va_hook_blocks.map_or(fn_merge, |(_, _, _, tm)| tm);

        writer.op(OP_SELECTION_MERGE, &[fn_merge, 0]);
        writer.op(
            OP_BRANCH_CONDITIONAL,
            &[valid_node, valid_entry, invalid_blk],
        );

        // --- Invalid branch: zero loads, return provisional OD-3 invalid ---
        writer.op(OP_LABEL, &[invalid_blk]);
        if let Some(((add_fn, bda), ok)) = invalid_ctx {
            self.bvh_telem_inc(writer, add_fn, bda, ku64(20), ok);
        }
        let invalid_res = writer.id();
        writer.op(
            OP_COMPOSITE_CONSTRUCT,
            &[
                ids.result_struct,
                invalid_res,
                ku32(spec.invalid[0]),
                ku32(spec.invalid[1]),
                ku32(spec.invalid[2]),
                ku32(spec.invalid[3]),
            ],
        );
        writer.op(OP_BRANCH, &[fn_merge]);

        let (eff_node_addr, hook_invalid_res) =
            if let Some((hook, translate_blk, translate_invalid_blk, translate_merge)) =
                va_hook_blocks
            {
                writer.op(OP_LABEL, &[translate_blk]);
                let node_bytes_u32 = writer.id();
                writer.op(OP_U_CONVERT, &[u32_ty, node_bytes_u32, node_bytes]);
                let translated_addr = writer.id();
                writer.op(
                    OP_FUNCTION_CALL,
                    &[
                        u64_ty,
                        translated_addr,
                        hook.function,
                        node_addr,
                        node_bytes_u32,
                    ],
                );
                let translated_ok = self.bvh_cmp(writer, OP_I_NOT_EQUAL, translated_addr, ku64(0));
                writer.op(OP_SELECTION_MERGE, &[translate_merge, 0]);
                writer.op(
                    OP_BRANCH_CONDITIONAL,
                    &[translated_ok, valid_dispatch, translate_invalid_blk],
                );

                writer.op(OP_LABEL, &[translate_invalid_blk]);
                if let Some(((add_fn, bda), ok)) = telem_ctx {
                    self.bvh_telem_inc(writer, add_fn, bda, ku64(20), ok);
                    self.bvh_telem_inc(writer, add_fn, bda, ku64(28), ok);
                }
                let trans_invalid_res = writer.id();
                writer.op(
                    OP_COMPOSITE_CONSTRUCT,
                    &[
                        ids.result_struct,
                        trans_invalid_res,
                        ku32(spec.invalid[0]),
                        ku32(spec.invalid[1]),
                        ku32(spec.invalid[2]),
                        ku32(spec.invalid[3]),
                    ],
                );
                writer.op(OP_BRANCH, &[translate_merge]);
                (
                    translated_addr,
                    Some((trans_invalid_res, translate_invalid_blk, translate_merge)),
                )
            } else {
                (node_addr, None)
            };

        // --- Valid dispatch: box16/box32 vs triangle (0..=3) ---
        writer.op(OP_LABEL, &[valid_dispatch]);
        writer.op(OP_SELECTION_MERGE, &[dispatch_merge, 0]);
        writer.op(OP_BRANCH_CONDITIONAL, &[is_box, box_prep, tri_entry]);

        // --- Box branch (box16/box32): CheckedPortable stays byte-identical;
        //     NativeFloatPreserve uses the optimized float/vector/sort path ---
        let (box_res, box_done) = if let Some((
            loop_header,
            loop_body,
            child_load_branch,
            load_b32,
            load_b16,
            bounds_merge,
            child_empty,
            child_merge,
            loop_cont,
            loop_merge,
        )) = checked_box_labels
        {
            // --- Valid box preparation ---
            writer.op(OP_LABEL, &[box_prep]);
            let mut ray_bad = self.bvh_is_nan(writer, extent);
            for &o in &orig {
                let nan = self.bvh_is_nan(writer, o);
                let inf = self.bvh_is_inf(writer, o);
                let bad = self.bvh_bool(writer, OP_LOGICAL_OR, nan, inf);
                ray_bad = self.bvh_bool(writer, OP_LOGICAL_OR, ray_bad, bad);
            }
            for &iv in &inv {
                let nan = self.bvh_is_nan(writer, iv);
                ray_bad = self.bvh_bool(writer, OP_LOGICAL_OR, ray_bad, nan);
            }
            let ext_canon = self.bvh_canon(writer, extent);
            let ext_key = self.bvh_key(writer, ext_canon);
            let steps = self.bvh_u32(writer, OP_IADD, grow, ku32(spec.grow_allowance_steps));
            writer.op(OP_BRANCH, &[loop_header]);

            // --- 4-child loop ---
            let next_i = writer.id();
            let next_ptrs = [writer.id(), writer.id(), writer.id(), writer.id()];
            let next_keys = [writer.id(), writer.id(), writer.id(), writer.id()];

            writer.op(OP_LABEL, &[loop_header]);
            let idx = writer.id();
            writer.op(OP_PHI, &[u32_ty, idx, ku32(0), box_prep, next_i, loop_cont]);
            let (miss_ptr, key_miss) = (ku32(spec.miss_pointer), ku32(u32::MAX));
            let (mut ptrs, mut keys) = ([0u32; 4], [0u32; 4]);
            for c in 0..4 {
                ptrs[c] = writer.id();
                writer.op(
                    OP_PHI,
                    &[u32_ty, ptrs[c], miss_ptr, box_prep, next_ptrs[c], loop_cont],
                );
                keys[c] = writer.id();
                writer.op(
                    OP_PHI,
                    &[u32_ty, keys[c], key_miss, box_prep, next_keys[c], loop_cont],
                );
            }
            let loop_cond = self.bvh_cmp(writer, OP_U_LESS_THAN, idx, ku32(4));
            writer.op(OP_LOOP_MERGE, &[loop_merge, loop_cont, 0]);
            writer.op(OP_BRANCH_CONDITIONAL, &[loop_cond, loop_body, loop_merge]);

            // --- Loop body: load child pointer, skip bounds if empty_child ---
            writer.op(OP_LABEL, &[loop_body]);
            let child_off = if spec.box16_child_offsets == spec.box32_child_offsets {
                self.bvh_select4(writer, idx, spec.box32_child_offsets)
            } else {
                let off16 = self.bvh_select4(writer, idx, spec.box16_child_offsets);
                let off32 = self.bvh_select4(writer, idx, spec.box32_child_offsets);
                self.bvh_sel(writer, u32_ty, is_box32, off32, off16)
            };
            let child_off64 = self.bvh_u64_from_u32(writer, child_off);
            let child_ptr_addr = self.bvh_u64(writer, OP_IADD, eff_node_addr, child_off64);
            let child_ptr = self.bvh_phys_load(writer, child_ptr_addr);
            let non_empty = self.bvh_cmp(writer, OP_I_NOT_EQUAL, child_ptr, ku32(spec.empty_child));
            writer.op(OP_SELECTION_MERGE, &[child_merge, 0]);
            writer.op(
                OP_BRANCH_CONDITIONAL,
                &[non_empty, child_load_branch, child_empty],
            );

            writer.op(OP_LABEL, &[child_empty]);
            writer.op(OP_BRANCH, &[child_merge]);

            // --- Load box32 (6 f32) or box16 (3 packed f16 pairs) ---
            writer.op(OP_LABEL, &[child_load_branch]);
            writer.op(OP_SELECTION_MERGE, &[bounds_merge, 0]);
            writer.op(OP_BRANCH_CONDITIONAL, &[is_box32, load_b32, load_b16]);

            writer.op(OP_LABEL, &[load_b32]);
            let b32_off = self.bvh_select4(writer, idx, spec.box32_bounds_offsets);
            let b32_off64 = self.bvh_u64_from_u32(writer, b32_off);
            let b32_base = self.bvh_u64(writer, OP_IADD, eff_node_addr, b32_off64);
            let mut b32 = [0u32; 6];
            for k in 0..6 {
                let addr = if k == 0 {
                    b32_base
                } else {
                    self.bvh_u64(writer, OP_IADD, b32_base, ku64((k * 4) as u64))
                };
                b32[k] = self.bvh_phys_load(writer, addr);
            }
            writer.op(OP_BRANCH, &[bounds_merge]);

            writer.op(OP_LABEL, &[load_b16]);
            let b16_off = self.bvh_select4(writer, idx, spec.box16_bounds_offsets);
            let b16_off64 = self.bvh_u64_from_u32(writer, b16_off);
            let b16_base = self.bvh_u64(writer, OP_IADD, eff_node_addr, b16_off64);
            let w0 = self.bvh_phys_load(writer, b16_base);
            let a1 = self.bvh_u64(writer, OP_IADD, b16_base, ku64(4));
            let w1 = self.bvh_phys_load(writer, a1);
            let a2 = self.bvh_u64(writer, OP_IADD, b16_base, ku64(8));
            let w2 = self.bvh_phys_load(writer, a2);
            let mut b16 = [0u32; 6];
            for (k, (word, high)) in [
                (w0, false),
                (w0, true),
                (w1, false),
                (w1, true),
                (w2, false),
                (w2, true),
            ]
            .into_iter()
            .enumerate()
            {
                let f = self.half_to_f32(writer, word, high, 0)?;
                b16[k] = self.bvh_bitcast(writer, u32_ty, f);
            }
            writer.op(OP_BRANCH, &[bounds_merge]);

            // --- Slab test (RFC 0017 §5.3 + §5.6 R1–R5) ---
            writer.op(OP_LABEL, &[bounds_merge]);
            let mut bounds = [0u32; 6];
            for k in 0..6 {
                bounds[k] = writer.id();
                writer.op(
                    OP_PHI,
                    &[u32_ty, bounds[k], b32[k], load_b32, b16[k], load_b16],
                );
            }
            let mut bounds_nan = self.bvh_is_nan(writer, bounds[0]);
            for &b in &bounds[1..] {
                let nan = self.bvh_is_nan(writer, b);
                bounds_nan = self.bvh_bool(writer, OP_LOGICAL_OR, bounds_nan, nan);
            }
            // Reject inverted AABBs (canonical min > canonical max on any axis).
            // `bvh_canon` maps both `-0.0` and `+0.0` to `+0.0`, so zero-thickness
            // boxes (including `[+0.0, -0.0]`) remain valid and are not inverted.
            let mut bounds_inverted = 0u32;
            for axis in 0..3 {
                let bmin_c = self.bvh_canon(writer, bounds[axis]);
                let bmin_k = self.bvh_key(writer, bmin_c);
                let bmax_c = self.bvh_canon(writer, bounds[axis + 3]);
                let bmax_k = self.bvh_key(writer, bmax_c);
                let inv_axis = self.bvh_cmp(writer, OP_U_GREATER_THAN, bmin_k, bmax_k);
                bounds_inverted = if axis == 0 {
                    inv_axis
                } else {
                    self.bvh_bool(writer, OP_LOGICAL_OR, bounds_inverted, inv_axis)
                };
            }
            let ray_or_nan = self.bvh_bool(writer, OP_LOGICAL_OR, ray_bad, bounds_nan);
            let child_bad = self.bvh_bool(writer, OP_LOGICAL_OR, ray_or_nan, bounds_inverted);

            let (key_pos_zero, key_pos_inf) = (ku32(0x8000_0000), ku32(0xFF80_0000));
            let (mut tnear, mut tfar) = (key_pos_zero, key_pos_inf);
            for axis in 0..3 {
                let nc = axis * 4;
                let d0 = self.bvh_fsub(
                    writer,
                    bounds[axis],
                    orig[axis],
                    ids.no_contraction.box_first[nc],
                );
                let t0_val =
                    self.bvh_fmul(writer, d0, inv[axis], ids.no_contraction.box_first[nc + 1]);
                let d1 = self.bvh_fsub(
                    writer,
                    bounds[axis + 3],
                    orig[axis],
                    ids.no_contraction.box_first[nc + 2],
                );
                let t1_val =
                    self.bvh_fmul(writer, d1, inv[axis], ids.no_contraction.box_first[nc + 3]);

                let t0_nan = self.bvh_is_nan(writer, t0_val);
                let t1_nan = self.bvh_is_nan(writer, t1_val);
                let skip = self.bvh_bool(writer, OP_LOGICAL_OR, t0_nan, t1_nan);
                let (k0, k1) = (self.bvh_key(writer, t0_val), self.bvh_key(writer, t1_val));
                let (kmin, kmax) = (self.bvh_umin(writer, k0, k1), self.bvh_umax(writer, k0, k1));
                let near_a = self.bvh_sel(writer, u32_ty, skip, key_pos_zero, kmin);
                let far_a = self.bvh_sel(writer, u32_ty, skip, key_pos_inf, kmax);
                tnear = self.bvh_umax(writer, tnear, near_a);
                tfar = self.bvh_umin(writer, tfar, far_a);
            }

            let tnear_dist = self.bvh_u32(writer, OP_I_SUB, tnear, key_pos_zero);
            let clamp_near = self.bvh_cmp(writer, OP_U_LESS_THAN_EQUAL, tnear_dist, steps);
            let tnear_sub = self.bvh_u32(writer, OP_I_SUB, tnear, steps);
            let tnear_g = self.bvh_sel(writer, u32_ty, clamp_near, key_pos_zero, tnear_sub);

            let tfar_room = self.bvh_u32(writer, OP_I_SUB, key_pos_inf, tfar);
            let clamp_far = self.bvh_cmp(writer, OP_U_LESS_THAN_EQUAL, tfar_room, steps);
            let tfar_add = self.bvh_u32(writer, OP_IADD, tfar, steps);
            let tfar_g = self.bvh_sel(writer, u32_ty, clamp_far, key_pos_inf, tfar_add);

            let upper = self.bvh_umin(writer, tfar_g, ext_key);
            let slab_hit = self.bvh_cmp(writer, OP_U_LESS_THAN_EQUAL, tnear_g, upper);
            let not_bad = self.bvh_not(writer, child_bad);
            let hit = self.bvh_bool(writer, OP_LOGICAL_AND, not_bad, slab_hit);
            if let Some(((add_fn, bda), ok)) = telem_ctx {
                let box_off = self.bvh_sel(writer, u64_ty, is_box32, ku64(4), ku64(0));
                self.bvh_telem_inc(writer, add_fn, bda, box_off, ok);

                // Mutually exclusive box-test outcomes partitioning `box16_tests + box32_tests`:
                //   hit -> [4] (off 16), slab_miss -> [15] (off 60),
                //   inverted_reject -> [8] (off 32), nan_reject -> [13] (off 52),
                //   ray_bad -> [14] (off 56).
                let not_ray_bad = self.bvh_not(writer, ray_bad);
                let not_bounds_nan = self.bvh_not(writer, bounds_nan);
                let nan_reject = self.bvh_bool(writer, OP_LOGICAL_AND, not_ray_bad, bounds_nan);
                let not_ray_or_nan =
                    self.bvh_bool(writer, OP_LOGICAL_AND, not_ray_bad, not_bounds_nan);
                let inverted_reject =
                    self.bvh_bool(writer, OP_LOGICAL_AND, not_ray_or_nan, bounds_inverted);
                let not_slab_hit = self.bvh_not(writer, slab_hit);
                let slab_miss = self.bvh_bool(writer, OP_LOGICAL_AND, not_bad, not_slab_hit);

                let out_off0 = self.bvh_sel(writer, u64_ty, nan_reject, ku64(52), ku64(56));
                let out_off1 = self.bvh_sel(writer, u64_ty, inverted_reject, ku64(32), out_off0);
                let out_off2 = self.bvh_sel(writer, u64_ty, slab_miss, ku64(60), out_off1);
                let out_off = self.bvh_sel(writer, u64_ty, hit, ku64(16), out_off2);
                self.bvh_telem_inc(writer, add_fn, bda, out_off, ok);

                // Mutually exclusive hit child-tag breakdown partitioning `box_hits`:
                //   box -> [9] (off 36), tri (nonzero) -> [10] (off 40),
                //   instance (tag 6) -> [11] (off 44),
                //   other (including child_ptr == 0) -> [12] (off 48).
                let box_hit_ok = self.bvh_bool(writer, OP_LOGICAL_AND, ok, hit);
                let child_shifted = if spec.type_shift == 0 {
                    child_ptr
                } else {
                    self.bvh_u32(
                        writer,
                        OP_SHIFT_RIGHT_LOGICAL,
                        child_ptr,
                        ku32(u32::from(spec.type_shift)),
                    )
                };
                let child_tag =
                    self.bvh_u32(writer, OP_BITWISE_AND, child_shifted, ku32(spec.type_mask));
                let child_is_b16 =
                    self.bvh_cmp(writer, OP_I_EQUAL, child_tag, ku32(spec.box16_node_type));
                let child_is_b32 =
                    self.bvh_cmp(writer, OP_I_EQUAL, child_tag, ku32(spec.box32_node_type));
                let child_is_box = self.bvh_bool(writer, OP_LOGICAL_OR, child_is_b16, child_is_b32);
                let child_tri_idx = if spec.tri_node_type == 0 {
                    child_tag
                } else {
                    self.bvh_u32(writer, OP_I_SUB, child_tag, ku32(spec.tri_node_type))
                };
                let child_nonzero = self.bvh_cmp(writer, OP_I_NOT_EQUAL, child_ptr, ku32(0));
                let child_tri_tag = self.bvh_cmp(writer, OP_U_LESS_THAN, child_tri_idx, ku32(4));
                let child_is_tri =
                    self.bvh_bool(writer, OP_LOGICAL_AND, child_nonzero, child_tri_tag);
                let child_is_inst = self.bvh_cmp(writer, OP_I_EQUAL, child_tag, ku32(6));
                let child_off0 = self.bvh_sel(writer, u64_ty, child_is_inst, ku64(44), ku64(48));
                let child_off1 = self.bvh_sel(writer, u64_ty, child_is_tri, ku64(40), child_off0);
                let child_off = self.bvh_sel(writer, u64_ty, child_is_box, ku64(36), child_off1);
                self.bvh_telem_inc(writer, add_fn, bda, child_off, box_hit_ok);
            }
            let tested_ptr = self.bvh_sel(writer, u32_ty, hit, child_ptr, miss_ptr);
            let tested_key = self.bvh_sel(writer, u32_ty, hit, tnear, key_miss);
            writer.op(OP_BRANCH, &[child_merge]);

            writer.op(OP_LABEL, &[child_merge]);
            let (child_res_ptr, child_res_key) = (writer.id(), writer.id());
            writer.op(
                OP_PHI,
                &[
                    u32_ty,
                    child_res_ptr,
                    tested_ptr,
                    bounds_merge,
                    miss_ptr,
                    child_empty,
                ],
            );
            writer.op(
                OP_PHI,
                &[
                    u32_ty,
                    child_res_key,
                    tested_key,
                    bounds_merge,
                    key_miss,
                    child_empty,
                ],
            );
            writer.op(OP_BRANCH, &[loop_cont]);

            writer.op(OP_LABEL, &[loop_cont]);
            for c in 0..4 {
                let is_c = self.bvh_cmp(writer, OP_I_EQUAL, idx, ku32(c as u32));
                writer.op(
                    OP_SELECT,
                    &[u32_ty, next_ptrs[c], is_c, child_res_ptr, ptrs[c]],
                );
                writer.op(
                    OP_SELECT,
                    &[u32_ty, next_keys[c], is_c, child_res_key, keys[c]],
                );
            }
            writer.op(OP_IADD, &[u32_ty, next_i, idx, ku32(1)]);
            writer.op(OP_BRANCH, &[loop_header]);

            // --- Stable 5-comparator sort on `(key, index)` ---
            writer.op(OP_LABEL, &[loop_merge]);
            let (mut sk, mut sp) = ([0u32; 4], ptrs);
            for c in 0..4 {
                let k64 = self.bvh_u64_from_u32(writer, keys[c]);
                let k_sh = self.bvh_u64(writer, OP_SHIFT_LEFT_LOGICAL, k64, ku64(2));
                sk[c] = self.bvh_u64(writer, OP_BITWISE_OR, k_sh, ku64(c as u64));
            }
            for &(a, b) in &[(0usize, 1usize), (2, 3), (0, 2), (1, 3), (1, 2)] {
                let swap = self.bvh_cmp(writer, OP_U_GREATER_THAN, sk[a], sk[b]);
                let nska = self.bvh_sel(writer, u64_ty, swap, sk[b], sk[a]);
                let nskb = self.bvh_sel(writer, u64_ty, swap, sk[a], sk[b]);
                let nspa = self.bvh_sel(writer, u32_ty, swap, sp[b], sp[a]);
                let nspb = self.bvh_sel(writer, u32_ty, swap, sp[a], sp[b]);
                (sk[a], sk[b], sp[a], sp[b]) = (nska, nskb, nspa, nspb);
            }
            let mut out_ptrs = [0u32; 4];
            for c in 0..4 {
                out_ptrs[c] = self.bvh_sel(writer, u32_ty, sort_enable, sp[c], ptrs[c]);
            }
            let box_res = writer.id();
            writer.op(
                OP_COMPOSITE_CONSTRUCT,
                &[
                    ids.result_struct,
                    box_res,
                    out_ptrs[0],
                    out_ptrs[1],
                    out_ptrs[2],
                    out_ptrs[3],
                ],
            );
            writer.op(OP_BRANCH, &[dispatch_merge]);
            (box_res, loop_merge)
        } else {
            self.emit_bvh_box_native(
                writer,
                ids,
                spec,
                box_prep,
                dispatch_merge,
                eff_node_addr,
                is_box32,
                grow,
                sort_enable,
                extent,
                orig,
                inv,
                telem_ctx,
            )
        };

        // --- Triangle branch (tags 0..=3, delegated to tri.rs) ---
        let (tri_res, tri_done) = self.emit_bvh_tri_branch(
            writer,
            ids,
            spec,
            tri_entry,
            dispatch_merge,
            eff_node_addr,
            tri_idx,
            tri_mode1,
            extent,
            orig,
            dir,
            inv,
            telem_ctx,
        );

        writer.op(OP_LABEL, &[dispatch_merge]);
        let dispatch_res = writer.id();
        writer.op(
            OP_PHI,
            &[
                ids.result_struct,
                dispatch_res,
                box_res,
                box_done,
                tri_res,
                tri_done,
            ],
        );
        writer.op(OP_BRANCH, &[post_dispatch_target]);

        let (valid_out_res, valid_out_blk) =
            if let Some((trans_invalid_res, translate_invalid_blk, translate_merge)) =
                hook_invalid_res
            {
                writer.op(OP_LABEL, &[translate_merge]);
                let translated_res = writer.id();
                writer.op(
                    OP_PHI,
                    &[
                        ids.result_struct,
                        translated_res,
                        dispatch_res,
                        dispatch_merge,
                        trans_invalid_res,
                        translate_invalid_blk,
                    ],
                );
                writer.op(OP_BRANCH, &[fn_merge]);
                (translated_res, translate_merge)
            } else {
                (dispatch_res, dispatch_merge)
            };

        writer.op(OP_LABEL, &[fn_merge]);
        let final_res = writer.id();
        writer.op(
            OP_PHI,
            &[
                ids.result_struct,
                final_res,
                valid_out_res,
                valid_out_blk,
                invalid_res,
                invalid_blk,
            ],
        );
        if let Some((samples, site)) = samples
            && let Some((_, telem_bda)) = telem
        {
            // The translated address does not dominate this block.
            let resolved_address = writer.id();
            writer.op(
                OP_PHI,
                &[
                    u64_ty,
                    resolved_address,
                    eff_node_addr,
                    valid_out_blk,
                    ku64(0),
                    invalid_blk,
                ],
            );
            self.call_bvh_sample(
                writer,
                samples,
                BvhSampleArgs {
                    telem_bda,
                    active,
                    site,
                    node_pointer: ptr,
                    node_type,
                    guest_address: node_addr,
                    resolved_address,
                    guards: [type_ok, is_known, in_size, in_va48],
                    descriptor: [t0, t1, t2, t3],
                    extent,
                    origin: orig,
                    direction: dir,
                    inverse_direction: inv,
                    result: final_res,
                },
            );
        }
        writer.op(OP_RETURN_VALUE, &[final_res]);
        writer.op(OP_FUNCTION_END, &[]);
        Ok(())
    }

    /// Count this test against the call limit. Returns whether the node is
    /// still to be tested and the telemetry condition for an invalid node.
    fn emit_bvh_call_limit(
        &self,
        writer: &mut Writer,
        calls: BvhCallIds,
        active: u32,
        valid_node: u32,
        telem: Option<((u32, u32), u32)>,
    ) -> (u32, Option<((u32, u32), u32)>) {
        let ku32 = |v: u32| self.u32_constants[&v];
        let limit = ku32(calls.bound());
        let count = writer.id();
        writer.op(OP_LOAD, &[self.u32_type, count, calls.variable]);
        let within = self.bvh_cmp(writer, OP_U_LESS_THAN, count, limit);
        // The first refused test is counted and no later one, so the count
        // cannot wrap round and let tests through again.
        let counts = self.bvh_cmp(writer, OP_U_LESS_THAN_EQUAL, count, limit);
        let counts = self.bvh_bool(writer, OP_LOGICAL_AND, active, counts);
        let step = self.bvh_sel(writer, self.u32_type, counts, ku32(1), ku32(0));
        let next = self.bvh_u32(writer, OP_IADD, count, step);
        writer.op(OP_STORE, &[calls.variable, next]);
        let valid = self.bvh_bool(writer, OP_LOGICAL_AND, valid_node, within);
        let telem = telem.map(|((add_fn, bda), ok)| {
            if let Some(offset) = calls.limit.counter_offset {
                // The first refused test: the count stood at the limit.
                let at_limit = self.bvh_cmp(writer, OP_I_EQUAL, count, limit);
                let first = self.bvh_bool(writer, OP_LOGICAL_AND, ok, at_limit);
                let offset = self.u64_constants[&u64::from(offset)];
                self.bvh_telem_inc(writer, add_fn, bda, offset, first);
            }
            let invalid = self.bvh_bool(writer, OP_LOGICAL_AND, ok, within);
            ((add_fn, bda), invalid)
        });
        (valid, telem)
    }

    /// Optimized `NativeFloatPreserve` box branch (steps 1–5):
    /// - Step 1: `box16` bounds unpacked via `UnpackHalf2x16` (safe because no
    ///   NaN payload from box bounds can reach any output, counter, or sample).
    /// - Step 2: unordered `OpFUnordGreaterThan` replaces six canon+key checks.
    /// - Step 3: slab intervals stay in `f32` across all three axes (no `fma`),
    ///   converting to keys once per child.
    /// - Step 4: stable 32-bit six-step adjacent compare-and-swap sort network.
    /// - Step 5: 3-op `bvh_key` and one 16-byte-aligned 128-bit vector node
    ///   read (when `Direct` and `granule_shift >= 4` with standard layouts),
    ///   falling back to 4-byte scalar loads under `GuestVaHook` or custom
    ///   layouts.
    #[allow(clippy::too_many_arguments)]
    fn emit_bvh_box_native(
        &self,
        writer: &mut Writer,
        ids: BvhHelperIds,
        spec: ResolvedBvhSpec,
        box_prep: u32,
        dispatch_merge: u32,
        eff_node_addr: u32,
        is_box32: u32,
        grow: u32,
        sort_enable: u32,
        extent: u32,
        orig: [u32; 3],
        inv: [u32; 3],
        telem_ctx: Option<((u32, u32), u32)>,
    ) -> (u32, u32) {
        let (u32_ty, f32_ty) = (self.u32_type, self.f32_type);
        let ku32 = |v: u32| self.u32_constants[&v];
        let ku64 = |v: u64| self.u64_constants[&v];
        let (miss_ptr, key_miss) = (ku32(spec.miss_pointer), ku32(u32::MAX));

        writer.op(OP_LABEL, &[box_prep]);
        let f_orig: [u32; 3] = std::array::from_fn(|a| self.bvh_bitcast(writer, f32_ty, orig[a]));
        let f_inv: [u32; 3] = std::array::from_fn(|a| self.bvh_bitcast(writer, f32_ty, inv[a]));

        let mut ray_bad = self.bvh_is_nan(writer, extent);
        for &o in &orig {
            let bad = self.bvh_is_non_finite(writer, o);
            ray_bad = self.bvh_bool(writer, OP_LOGICAL_OR, ray_bad, bad);
        }
        for &f_iv in &f_inv {
            let nan = self.bvh_f_is_nan(writer, f_iv);
            ray_bad = self.bvh_bool(writer, OP_LOGICAL_OR, ray_bad, nan);
        }
        let ext_canon = self.bvh_canon(writer, extent);
        let ext_key = self.bvh_key(writer, ext_canon);
        let steps = self.bvh_u32(writer, OP_IADD, grow, ku32(spec.grow_allowance_steps));

        let address_mode = if ids.va_hook.is_some() {
            BvhAddressMode::GuestVaHook
        } else {
            BvhAddressMode::Direct
        };
        let (ptrs, keys, sort_blk) = if box_uses_vec4_loads(spec, address_mode) {
            // Step 5: single 128-bit vector read of the whole node (16-byte aligned).
            let q0 = self.bvh_phys_load_uvec4(writer, eff_node_addr);
            let child_ptrs: [u32; 4] =
                std::array::from_fn(|c| self.bvh_extract(writer, u32_ty, q0, c as u32));
            let (load_b32_node, load_b16_node, node_loaded) =
                (writer.id(), writer.id(), writer.id());
            writer.op(OP_SELECTION_MERGE, &[node_loaded, 0]);
            writer.op(
                OP_BRANCH_CONDITIONAL,
                &[is_box32, load_b32_node, load_b16_node],
            );

            // box32: 6 aligned vec4<f32> loads at offsets 16, 32, 48, 64, 80, 96.
            writer.op(OP_LABEL, &[load_b32_node]);
            let mut b32_f = [0u32; 24];
            for (v_idx, byte_off) in [16u64, 32, 48, 64, 80, 96].into_iter().enumerate() {
                let addr = self.bvh_u64(writer, OP_IADD, eff_node_addr, ku64(byte_off));
                let vec = self.bvh_phys_load_v4float(writer, addr);
                for lane in 0..4usize {
                    b32_f[v_idx * 4 + lane] = self.bvh_extract(writer, f32_ty, vec, lane as u32);
                }
            }
            writer.op(OP_BRANCH, &[node_loaded]);

            // box16: 3 aligned uvec4 loads at offsets 16, 32, 48 + 12 UnpackHalf2x16.
            writer.op(OP_LABEL, &[load_b16_node]);
            let mut b16_f = [0u32; 24];
            for (v_idx, byte_off) in [16u64, 32, 48].into_iter().enumerate() {
                let addr = self.bvh_u64(writer, OP_IADD, eff_node_addr, ku64(byte_off));
                let vec = self.bvh_phys_load_uvec4(writer, addr);
                for lane in 0..4usize {
                    let word = self.bvh_extract(writer, u32_ty, vec, lane as u32);
                    let (lo_f, hi_f) = self.bvh_unpack_half2x16_f32(writer, word);
                    let dst = (v_idx * 4 + lane) * 2;
                    b16_f[dst] = lo_f;
                    b16_f[dst + 1] = hi_f;
                }
            }
            writer.op(OP_BRANCH, &[node_loaded]);

            writer.op(OP_LABEL, &[node_loaded]);
            let mut all_bounds_f = [0u32; 24];
            for k in 0..24 {
                all_bounds_f[k] = writer.id();
                writer.op(
                    OP_PHI,
                    &[
                        f32_ty,
                        all_bounds_f[k],
                        b32_f[k],
                        load_b32_node,
                        b16_f[k],
                        load_b16_node,
                    ],
                );
            }

            let mut cur_blk = node_loaded;
            let mut ptrs = [0u32; 4];
            let mut keys = [0u32; 4];
            for c in 0..4usize {
                let child_test = writer.id();
                let child_merge = writer.id();
                let child_ptr = child_ptrs[c];
                let non_empty =
                    self.bvh_cmp(writer, OP_I_NOT_EQUAL, child_ptr, ku32(spec.empty_child));
                writer.op(OP_SELECTION_MERGE, &[child_merge, 0]);
                writer.op(OP_BRANCH_CONDITIONAL, &[non_empty, child_test, child_merge]);

                writer.op(OP_LABEL, &[child_test]);
                let bounds_f: [u32; 6] = std::array::from_fn(|k| all_bounds_f[c * 6 + k]);
                let (tested_ptr, tested_key) = self.emit_bvh_native_child_slab(
                    writer,
                    spec,
                    is_box32,
                    child_ptr,
                    bounds_f,
                    ray_bad,
                    f_orig,
                    f_inv,
                    ext_key,
                    steps,
                    ids.no_contraction.box_child(c),
                    telem_ctx,
                );
                writer.op(OP_BRANCH, &[child_merge]);

                writer.op(OP_LABEL, &[child_merge]);
                ptrs[c] = writer.id();
                writer.op(
                    OP_PHI,
                    &[u32_ty, ptrs[c], tested_ptr, child_test, miss_ptr, cur_blk],
                );
                keys[c] = writer.id();
                writer.op(
                    OP_PHI,
                    &[u32_ty, keys[c], tested_key, child_test, key_miss, cur_blk],
                );
                cur_blk = child_merge;
            }
            (ptrs, keys, cur_blk)
        } else {
            // Address alignment not statically known (e.g. GuestVaHook) or
            // non-standard layout: 4-byte-aligned scalar loads in a 4-child loop.
            let (loop_header, loop_body, child_load_branch, load_b32, load_b16) = (
                writer.id(),
                writer.id(),
                writer.id(),
                writer.id(),
                writer.id(),
            );
            let (bounds_merge, child_empty, child_merge, loop_cont, loop_merge) = (
                writer.id(),
                writer.id(),
                writer.id(),
                writer.id(),
                writer.id(),
            );
            writer.op(OP_BRANCH, &[loop_header]);

            let next_i = writer.id();
            let next_ptrs = [writer.id(), writer.id(), writer.id(), writer.id()];
            let next_keys = [writer.id(), writer.id(), writer.id(), writer.id()];

            writer.op(OP_LABEL, &[loop_header]);
            let idx = writer.id();
            writer.op(OP_PHI, &[u32_ty, idx, ku32(0), box_prep, next_i, loop_cont]);
            let (mut ptrs, mut keys) = ([0u32; 4], [0u32; 4]);
            for c in 0..4 {
                ptrs[c] = writer.id();
                writer.op(
                    OP_PHI,
                    &[u32_ty, ptrs[c], miss_ptr, box_prep, next_ptrs[c], loop_cont],
                );
                keys[c] = writer.id();
                writer.op(
                    OP_PHI,
                    &[u32_ty, keys[c], key_miss, box_prep, next_keys[c], loop_cont],
                );
            }
            let loop_cond = self.bvh_cmp(writer, OP_U_LESS_THAN, idx, ku32(4));
            writer.op(OP_LOOP_MERGE, &[loop_merge, loop_cont, 0]);
            writer.op(OP_BRANCH_CONDITIONAL, &[loop_cond, loop_body, loop_merge]);

            writer.op(OP_LABEL, &[loop_body]);
            let child_off = if spec.box16_child_offsets == spec.box32_child_offsets {
                self.bvh_select4(writer, idx, spec.box32_child_offsets)
            } else {
                let off16 = self.bvh_select4(writer, idx, spec.box16_child_offsets);
                let off32 = self.bvh_select4(writer, idx, spec.box32_child_offsets);
                self.bvh_sel(writer, u32_ty, is_box32, off32, off16)
            };
            let child_off64 = self.bvh_u64_from_u32(writer, child_off);
            let child_ptr_addr = self.bvh_u64(writer, OP_IADD, eff_node_addr, child_off64);
            let child_ptr = self.bvh_phys_load(writer, child_ptr_addr);
            let non_empty = self.bvh_cmp(writer, OP_I_NOT_EQUAL, child_ptr, ku32(spec.empty_child));
            writer.op(OP_SELECTION_MERGE, &[child_merge, 0]);
            writer.op(
                OP_BRANCH_CONDITIONAL,
                &[non_empty, child_load_branch, child_empty],
            );

            writer.op(OP_LABEL, &[child_empty]);
            writer.op(OP_BRANCH, &[child_merge]);

            writer.op(OP_LABEL, &[child_load_branch]);
            writer.op(OP_SELECTION_MERGE, &[bounds_merge, 0]);
            writer.op(OP_BRANCH_CONDITIONAL, &[is_box32, load_b32, load_b16]);

            writer.op(OP_LABEL, &[load_b32]);
            let b32_off = self.bvh_select4(writer, idx, spec.box32_bounds_offsets);
            let b32_off64 = self.bvh_u64_from_u32(writer, b32_off);
            let b32_base = self.bvh_u64(writer, OP_IADD, eff_node_addr, b32_off64);
            let mut b32 = [0u32; 6];
            for k in 0..6 {
                let addr = if k == 0 {
                    b32_base
                } else {
                    self.bvh_u64(writer, OP_IADD, b32_base, ku64((k * 4) as u64))
                };
                let raw = self.bvh_phys_load(writer, addr);
                b32[k] = self.bvh_bitcast(writer, f32_ty, raw);
            }
            writer.op(OP_BRANCH, &[bounds_merge]);

            writer.op(OP_LABEL, &[load_b16]);
            let b16_off = self.bvh_select4(writer, idx, spec.box16_bounds_offsets);
            let b16_off64 = self.bvh_u64_from_u32(writer, b16_off);
            let b16_base = self.bvh_u64(writer, OP_IADD, eff_node_addr, b16_off64);
            let w0 = self.bvh_phys_load(writer, b16_base);
            let a1 = self.bvh_u64(writer, OP_IADD, b16_base, ku64(4));
            let w1 = self.bvh_phys_load(writer, a1);
            let a2 = self.bvh_u64(writer, OP_IADD, b16_base, ku64(8));
            let w2 = self.bvh_phys_load(writer, a2);
            let (b0, b1) = self.bvh_unpack_half2x16_f32(writer, w0);
            let (b2, b3) = self.bvh_unpack_half2x16_f32(writer, w1);
            let (b4, b5) = self.bvh_unpack_half2x16_f32(writer, w2);
            let b16 = [b0, b1, b2, b3, b4, b5];
            writer.op(OP_BRANCH, &[bounds_merge]);

            writer.op(OP_LABEL, &[bounds_merge]);
            let mut bounds_f = [0u32; 6];
            for k in 0..6 {
                bounds_f[k] = writer.id();
                writer.op(
                    OP_PHI,
                    &[f32_ty, bounds_f[k], b32[k], load_b32, b16[k], load_b16],
                );
            }
            let (tested_ptr, tested_key) = self.emit_bvh_native_child_slab(
                writer,
                spec,
                is_box32,
                child_ptr,
                bounds_f,
                ray_bad,
                f_orig,
                f_inv,
                ext_key,
                steps,
                ids.no_contraction.box_child(0),
                telem_ctx,
            );
            writer.op(OP_BRANCH, &[child_merge]);

            writer.op(OP_LABEL, &[child_merge]);
            let (child_res_ptr, child_res_key) = (writer.id(), writer.id());
            writer.op(
                OP_PHI,
                &[
                    u32_ty,
                    child_res_ptr,
                    tested_ptr,
                    bounds_merge,
                    miss_ptr,
                    child_empty,
                ],
            );
            writer.op(
                OP_PHI,
                &[
                    u32_ty,
                    child_res_key,
                    tested_key,
                    bounds_merge,
                    key_miss,
                    child_empty,
                ],
            );
            writer.op(OP_BRANCH, &[loop_cont]);

            writer.op(OP_LABEL, &[loop_cont]);
            for c in 0..4 {
                let is_c = self.bvh_cmp(writer, OP_I_EQUAL, idx, ku32(c as u32));
                writer.op(
                    OP_SELECT,
                    &[u32_ty, next_ptrs[c], is_c, child_res_ptr, ptrs[c]],
                );
                writer.op(
                    OP_SELECT,
                    &[u32_ty, next_keys[c], is_c, child_res_key, keys[c]],
                );
            }
            writer.op(OP_IADD, &[u32_ty, next_i, idx, ku32(1)]);
            writer.op(OP_BRANCH, &[loop_header]);

            writer.op(OP_LABEL, &[loop_merge]);
            (ptrs, keys, loop_merge)
        };

        // Step 4: stable 32-bit 6-step adjacent sorting network.
        let sp = self.bvh_sort_u32_network(writer, keys, ptrs);
        let mut out_ptrs = [0u32; 4];
        for c in 0..4 {
            out_ptrs[c] = self.bvh_sel(writer, u32_ty, sort_enable, sp[c], ptrs[c]);
        }
        let box_res = writer.id();
        writer.op(
            OP_COMPOSITE_CONSTRUCT,
            &[
                ids.result_struct,
                box_res,
                out_ptrs[0],
                out_ptrs[1],
                out_ptrs[2],
                out_ptrs[3],
            ],
        );
        writer.op(OP_BRANCH, &[dispatch_merge]);
        (box_res, sort_blk)
    }

    /// Emit one child's bounds check (Step 2), `f32` slab test (Step 3), growth
    /// & extent clip, telemetry (unchanged when enabled), and hit selection for
    /// `NativeFloatPreserve`.
    #[allow(clippy::too_many_arguments)]
    fn emit_bvh_native_child_slab(
        &self,
        writer: &mut Writer,
        spec: ResolvedBvhSpec,
        is_box32: u32,
        child_ptr: u32,
        bounds_f: [u32; 6],
        ray_bad: u32,
        f_orig: [u32; 3],
        f_inv: [u32; 3],
        ext_key: u32,
        steps: u32,
        nc: &[u32],
        telem_ctx: Option<((u32, u32), u32)>,
    ) -> (u32, u32) {
        let (u32_ty, u64_ty) = (self.u32_type, self.u64_type);
        let ku32 = |v: u32| self.u32_constants[&v];
        let ku64 = |v: u64| self.u64_constants[&v];
        let (miss_ptr, key_miss) = (ku32(spec.miss_pointer), ku32(u32::MAX));
        let (key_pos_zero, key_pos_inf) = (ku32(0x8000_0000), ku32(0xFF80_0000));

        // Step 2: unordered float compares catch both NaN bounds and inverted
        // axes (`min > max`) in one compare per axis while keeping `[+0, -0]`
        // and equal-bound zero-thickness boxes valid.
        let bounds_bad = self.bvh_bounds_bad_native(writer, bounds_f);
        let child_bad = self.bvh_bool(writer, OP_LOGICAL_OR, ray_bad, bounds_bad);

        // Step 3: f32 slab test across the three axes, converting to keys once.
        let (tnear, tfar) = self.bvh_slab_native(writer, bounds_f, f_orig, f_inv, nc);

        let tnear_dist = self.bvh_u32(writer, OP_I_SUB, tnear, key_pos_zero);
        let clamp_near = self.bvh_cmp(writer, OP_U_LESS_THAN_EQUAL, tnear_dist, steps);
        let tnear_sub = self.bvh_u32(writer, OP_I_SUB, tnear, steps);
        let tnear_g = self.bvh_sel(writer, u32_ty, clamp_near, key_pos_zero, tnear_sub);

        let tfar_room = self.bvh_u32(writer, OP_I_SUB, key_pos_inf, tfar);
        let clamp_far = self.bvh_cmp(writer, OP_U_LESS_THAN_EQUAL, tfar_room, steps);
        let tfar_add = self.bvh_u32(writer, OP_IADD, tfar, steps);
        let tfar_g = self.bvh_sel(writer, u32_ty, clamp_far, key_pos_inf, tfar_add);

        let upper = self.bvh_umin(writer, tfar_g, ext_key);
        let slab_hit = self.bvh_cmp(writer, OP_U_LESS_THAN_EQUAL, tnear_g, upper);
        let not_bad = self.bvh_not(writer, child_bad);
        let hit = self.bvh_bool(writer, OP_LOGICAL_AND, not_bad, slab_hit);

        if let Some(((add_fn, bda), ok)) = telem_ctx {
            let box_off = self.bvh_sel(writer, u64_ty, is_box32, ku64(4), ku64(0));
            self.bvh_telem_inc(writer, add_fn, bda, box_off, ok);

            let mut bounds_nan = self.bvh_f_is_nan(writer, bounds_f[0]);
            for &b in &bounds_f[1..] {
                let nan = self.bvh_f_is_nan(writer, b);
                bounds_nan = self.bvh_bool(writer, OP_LOGICAL_OR, bounds_nan, nan);
            }
            let not_ray_bad = self.bvh_not(writer, ray_bad);
            let not_bounds_nan = self.bvh_not(writer, bounds_nan);
            let nan_reject = self.bvh_bool(writer, OP_LOGICAL_AND, not_ray_bad, bounds_nan);
            let not_ray_or_nan = self.bvh_bool(writer, OP_LOGICAL_AND, not_ray_bad, not_bounds_nan);
            // When `bounds_nan` is false, `bounds_bad` holds iff an axis is inverted.
            let inverted_reject = self.bvh_bool(writer, OP_LOGICAL_AND, not_ray_or_nan, bounds_bad);
            let not_slab_hit = self.bvh_not(writer, slab_hit);
            let slab_miss = self.bvh_bool(writer, OP_LOGICAL_AND, not_bad, not_slab_hit);

            let out_off0 = self.bvh_sel(writer, u64_ty, nan_reject, ku64(52), ku64(56));
            let out_off1 = self.bvh_sel(writer, u64_ty, inverted_reject, ku64(32), out_off0);
            let out_off2 = self.bvh_sel(writer, u64_ty, slab_miss, ku64(60), out_off1);
            let out_off = self.bvh_sel(writer, u64_ty, hit, ku64(16), out_off2);
            self.bvh_telem_inc(writer, add_fn, bda, out_off, ok);

            let box_hit_ok = self.bvh_bool(writer, OP_LOGICAL_AND, ok, hit);
            let child_shifted = if spec.type_shift == 0 {
                child_ptr
            } else {
                self.bvh_u32(
                    writer,
                    OP_SHIFT_RIGHT_LOGICAL,
                    child_ptr,
                    ku32(u32::from(spec.type_shift)),
                )
            };
            let child_tag =
                self.bvh_u32(writer, OP_BITWISE_AND, child_shifted, ku32(spec.type_mask));
            let child_is_b16 =
                self.bvh_cmp(writer, OP_I_EQUAL, child_tag, ku32(spec.box16_node_type));
            let child_is_b32 =
                self.bvh_cmp(writer, OP_I_EQUAL, child_tag, ku32(spec.box32_node_type));
            let child_is_box = self.bvh_bool(writer, OP_LOGICAL_OR, child_is_b16, child_is_b32);
            let child_tri_idx = if spec.tri_node_type == 0 {
                child_tag
            } else {
                self.bvh_u32(writer, OP_I_SUB, child_tag, ku32(spec.tri_node_type))
            };
            let child_nonzero = self.bvh_cmp(writer, OP_I_NOT_EQUAL, child_ptr, ku32(0));
            let child_tri_tag = self.bvh_cmp(writer, OP_U_LESS_THAN, child_tri_idx, ku32(4));
            let child_is_tri = self.bvh_bool(writer, OP_LOGICAL_AND, child_nonzero, child_tri_tag);
            let child_is_inst = self.bvh_cmp(writer, OP_I_EQUAL, child_tag, ku32(6));
            let child_off0 = self.bvh_sel(writer, u64_ty, child_is_inst, ku64(44), ku64(48));
            let child_off1 = self.bvh_sel(writer, u64_ty, child_is_tri, ku64(40), child_off0);
            let child_off = self.bvh_sel(writer, u64_ty, child_is_box, ku64(36), child_off1);
            self.bvh_telem_inc(writer, add_fn, bda, child_off, box_hit_ok);
        }

        let tested_ptr = self.bvh_sel(writer, u32_ty, hit, child_ptr, miss_ptr);
        let tested_key = self.bvh_sel(writer, u32_ty, hit, tnear, key_miss);
        (tested_ptr, tested_key)
    }

    /// Step 2: reject any child with a NaN bound or an inverted axis
    /// (`min > max`) using three unordered float comparisons.
    ///
    /// Denormals follow the device. Where they are kept, an axis whose two bounds are
    /// denormal and inverted is rejected; `CheckedPortable` reads both as zero and accepts it.
    fn bvh_bounds_bad_native(&self, writer: &mut Writer, bounds_f: [u32; 6]) -> u32 {
        let bad0 = self.bvh_cmp(writer, OP_F_UNORD_GREATER_THAN, bounds_f[0], bounds_f[3]);
        let bad1 = self.bvh_cmp(writer, OP_F_UNORD_GREATER_THAN, bounds_f[1], bounds_f[4]);
        let bad2 = self.bvh_cmp(writer, OP_F_UNORD_GREATER_THAN, bounds_f[2], bounds_f[5]);
        let bad01 = self.bvh_bool(writer, OP_LOGICAL_OR, bad0, bad1);
        self.bvh_bool(writer, OP_LOGICAL_OR, bad01, bad2)
    }

    /// Step 3: `f32` slab intersection across X/Y/Z with `NoContraction`
    /// `OpFSub` + `OpFMul` (no `fma`), R3 NaN-axis skip keeping NaNs out of
    /// `FMax`/`FMin`, and a single `(tnear, tfar)` canonical key conversion.
    fn bvh_slab_native(
        &self,
        writer: &mut Writer,
        bounds_f: [u32; 6],
        f_orig: [u32; 3],
        f_inv: [u32; 3],
        nc: &[u32],
    ) -> (u32, u32) {
        let f_pos_zero = self.f32_constants[&0x0000_0000];
        let f_pos_inf = self.f32_constants[&0x7F80_0000];
        let mut tnear_f = f_pos_zero;
        let mut tfar_f = f_pos_inf;
        for axis in 0..3 {
            let base = axis * 4;
            let d0 = self.bvh_f32_op(writer, OP_FSUB, bounds_f[axis], f_orig[axis], nc[base]);
            let t0 = self.bvh_f32_op(writer, OP_FMUL, d0, f_inv[axis], nc[base + 1]);
            let d1 = self.bvh_f32_op(
                writer,
                OP_FSUB,
                bounds_f[axis + 3],
                f_orig[axis],
                nc[base + 2],
            );
            let t1 = self.bvh_f32_op(writer, OP_FMUL, d1, f_inv[axis], nc[base + 3]);

            // Ordered compares simultaneously sort (t0, t1) and test for R3 NaN
            // (0 * Inf) on either slab endpoint: if either is NaN, both
            // compares are false, so valid is false and the axis falls back to
            // (+0.0, +Inf) with no NaN ever reaching FMax/FMin.
            let t0_lt_t1 = self.bvh_cmp(writer, OP_F_ORD_LESS_THAN, t0, t1);
            let t0_ge_t1 = self.bvh_cmp(writer, OP_F_ORD_GREATER_THAN_EQUAL, t0, t1);
            let valid = self.bvh_bool(writer, OP_LOGICAL_OR, t0_lt_t1, t0_ge_t1);
            let near_raw = self.bvh_sel(writer, self.f32_type, t0_lt_t1, t0, t1);
            let far_raw = self.bvh_sel(writer, self.f32_type, t0_lt_t1, t1, t0);
            let near_a = self.bvh_sel(writer, self.f32_type, valid, near_raw, f_pos_zero);
            let far_a = self.bvh_sel(writer, self.f32_type, valid, far_raw, f_pos_inf);

            tnear_f = self.bvh_fmax(writer, tnear_f, near_a);
            tfar_f = if axis == 0 {
                far_a
            } else {
                self.bvh_fmin(writer, tfar_f, far_a)
            };
        }

        let tnear_u = self.bvh_bitcast(writer, self.u32_type, tnear_f);
        let tfar_u = self.bvh_bitcast(writer, self.u32_type, tfar_f);
        let tnear_c = self.bvh_canon(writer, tnear_u);
        let tfar_c = self.bvh_canon(writer, tfar_u);
        (self.bvh_key(writer, tnear_c), self.bvh_key(writer, tfar_c))
    }

    /// Step 4: stable 4-element 32-bit sorting network of six adjacent
    /// compare-and-swap steps with strict `>` (odd-even transposition sort).
    /// Swapping only adjacent elements on strict `>` preserves child-index
    /// tie order without widening keys to 64 bits.
    fn bvh_sort_u32_network(
        &self,
        writer: &mut Writer,
        mut sk: [u32; 4],
        mut sp: [u32; 4],
    ) -> [u32; 4] {
        let u32_ty = self.u32_type;
        let steps = [(0usize, 1usize), (2, 3), (1, 2), (0, 1), (2, 3), (1, 2)];
        for (step_idx, &(a, b)) in steps.iter().enumerate() {
            let swap = self.bvh_cmp(writer, OP_U_GREATER_THAN, sk[a], sk[b]);
            let nspa = self.bvh_sel(writer, u32_ty, swap, sp[b], sp[a]);
            let nspb = self.bvh_sel(writer, u32_ty, swap, sp[a], sp[b]);
            (sp[a], sp[b]) = (nspa, nspb);
            if step_idx + 1 < steps.len() {
                let nska = self.bvh_sel(writer, u32_ty, swap, sk[b], sk[a]);
                let nskb = self.bvh_sel(writer, u32_ty, swap, sk[a], sk[b]);
                (sk[a], sk[b]) = (nska, nskb);
            }
        }
        sp
    }

    /// Step 1: unpack two IEEE binary16 values from a `u32` via `UnpackHalf2x16`
    /// into two `f32` SSA values.
    fn bvh_unpack_half2x16_f32(&self, writer: &mut Writer, word: u32) -> (u32, u32) {
        let v2f = self.v2float_type.expect("v2float for BVH UnpackHalf2x16");
        let pair = writer.id();
        writer.op(
            OP_EXT_INST,
            &[v2f, pair, self.glsl, GLSL_UNPACK_HALF_2X16, word],
        );
        let lo = self.bvh_extract(writer, self.f32_type, pair, 0);
        let hi = self.bvh_extract(writer, self.f32_type, pair, 1);
        (lo, hi)
    }

    pub(super) fn bvh_extract(
        &self,
        writer: &mut Writer,
        ty: u32,
        composite: u32,
        idx: u32,
    ) -> u32 {
        let id = writer.id();
        writer.op(OP_COMPOSITE_EXTRACT, &[ty, id, composite, idx]);
        id
    }

    pub(super) fn bvh_f32_op(
        &self,
        writer: &mut Writer,
        op: u32,
        a: u32,
        b: u32,
        nc_id: u32,
    ) -> u32 {
        writer.op(op, &[self.f32_type, nc_id, a, b]);
        nc_id
    }

    fn bvh_fmin(&self, writer: &mut Writer, a: u32, b: u32) -> u32 {
        let id = writer.id();
        writer.op(
            OP_EXT_INST,
            &[self.f32_type, id, self.glsl, GLSL_F_MIN, a, b],
        );
        id
    }

    fn bvh_fmax(&self, writer: &mut Writer, a: u32, b: u32) -> u32 {
        let id = writer.id();
        writer.op(
            OP_EXT_INST,
            &[self.f32_type, id, self.glsl, GLSL_F_MAX, a, b],
        );
        id
    }

    fn bvh_f_is_nan(&self, writer: &mut Writer, f: u32) -> u32 {
        let id = writer.id();
        writer.op(OP_IS_NAN, &[self.bool_type, id, f]);
        id
    }

    pub(super) fn bvh_phys_load_uvec4(&self, writer: &mut Writer, addr: u32) -> u32 {
        let ptr_ty = self
            .bvh_uvec4_pointer
            .expect("uvec4 physical pointer for 128-bit BVH loads");
        let uvec4_ty = self.uvec4_type.expect("uvec4 for 128-bit BVH loads");
        let ptr = writer.id();
        writer.op(OP_CONVERT_U_TO_PTR, &[ptr_ty, ptr, addr]);
        let val = writer.id();
        writer.op(OP_LOAD, &[uvec4_ty, val, ptr, MEMORY_ACCESS_ALIGNED, 16]);
        val
    }

    fn bvh_phys_load_v4float(&self, writer: &mut Writer, addr: u32) -> u32 {
        let ptr_ty = self
            .bvh_v4float_pointer
            .expect("v4float physical pointer for 128-bit box32 loads");
        let v4f_ty = self.v4float_type.expect("v4float for 128-bit box32 loads");
        let ptr = writer.id();
        writer.op(OP_CONVERT_U_TO_PTR, &[ptr_ty, ptr, addr]);
        let val = writer.id();
        writer.op(OP_LOAD, &[v4f_ty, val, ptr, MEMORY_ACCESS_ALIGNED, 16]);
        val
    }

    pub(super) fn bvh_u32(&self, writer: &mut Writer, op: u32, a: u32, b: u32) -> u32 {
        let id = writer.id();
        writer.op(op, &[self.u32_type, id, a, b]);
        id
    }

    pub(super) fn bvh_u64(&self, writer: &mut Writer, op: u32, a: u32, b: u32) -> u32 {
        let id = writer.id();
        writer.op(op, &[self.u64_type, id, a, b]);
        id
    }

    pub(super) fn bvh_u64_from_u32(&self, writer: &mut Writer, a: u32) -> u32 {
        let id = writer.id();
        writer.op(OP_U_CONVERT, &[self.u64_type, id, a]);
        id
    }

    pub(super) fn bvh_cmp(&self, writer: &mut Writer, op: u32, a: u32, b: u32) -> u32 {
        let id = writer.id();
        writer.op(op, &[self.bool_type, id, a, b]);
        id
    }

    pub(super) fn bvh_bool(&self, writer: &mut Writer, op: u32, a: u32, b: u32) -> u32 {
        let id = writer.id();
        writer.op(op, &[self.bool_type, id, a, b]);
        id
    }

    pub(super) fn bvh_not(&self, writer: &mut Writer, a: u32) -> u32 {
        let id = writer.id();
        writer.op(OP_LOGICAL_NOT, &[self.bool_type, id, a]);
        id
    }

    pub(super) fn bvh_sel(&self, writer: &mut Writer, ty: u32, cond: u32, t: u32, f: u32) -> u32 {
        let id = writer.id();
        writer.op(OP_SELECT, &[ty, id, cond, t, f]);
        id
    }

    pub(super) fn bvh_bitcast(&self, writer: &mut Writer, ty: u32, val: u32) -> u32 {
        let id = writer.id();
        writer.op(OP_BITCAST, &[ty, id, val]);
        id
    }

    fn bvh_umin(&self, writer: &mut Writer, a: u32, b: u32) -> u32 {
        let id = writer.id();
        writer.op(
            OP_EXT_INST,
            &[self.u32_type, id, self.glsl, GLSL_U_MIN, a, b],
        );
        id
    }

    pub(super) fn bvh_umax(&self, writer: &mut Writer, a: u32, b: u32) -> u32 {
        let id = writer.id();
        writer.op(
            OP_EXT_INST,
            &[self.u32_type, id, self.glsl, GLSL_U_MAX, a, b],
        );
        id
    }

    pub(super) fn bvh_phys_load(&self, writer: &mut Writer, addr: u32) -> u32 {
        let ptr = writer.id();
        writer.op(OP_CONVERT_U_TO_PTR, &[self.value_pointer, ptr, addr]);
        let val = writer.id();
        writer.op(
            OP_LOAD,
            &[self.u32_type, val, ptr, MEMORY_ACCESS_ALIGNED, 4],
        );
        val
    }

    pub(super) fn bvh_telem_inc(
        &self,
        writer: &mut Writer,
        telem_add_fn: u32,
        telem_bda: u32,
        byte_off: u32,
        cond: u32,
    ) {
        let addr = self.bvh_u64(writer, OP_IADD, telem_bda, byte_off);
        let old = writer.id();
        writer.op(
            OP_FUNCTION_CALL,
            &[
                self.u32_type,
                old,
                telem_add_fn,
                addr,
                self.u32_constants[&1],
                cond,
            ],
        );
    }

    pub(super) fn bvh_select4(&self, writer: &mut Writer, idx: u32, vals: [u32; 4]) -> u32 {
        let ku32 = |v: u32| self.u32_constants[&v];
        let is0 = self.bvh_cmp(writer, OP_I_EQUAL, idx, ku32(0));
        let is2 = self.bvh_cmp(writer, OP_I_EQUAL, idx, ku32(2));
        let lt2 = self.bvh_cmp(writer, OP_U_LESS_THAN, idx, ku32(2));
        let s01 = self.bvh_sel(writer, self.u32_type, is0, ku32(vals[0]), ku32(vals[1]));
        let s23 = self.bvh_sel(writer, self.u32_type, is2, ku32(vals[2]), ku32(vals[3]));
        self.bvh_sel(writer, self.u32_type, lt2, s01, s23)
    }

    pub(super) fn bvh_is_nan(&self, writer: &mut Writer, x: u32) -> u32 {
        let ku32 = |v: u32| self.u32_constants[&v];
        let abs = self.bvh_u32(writer, OP_BITWISE_AND, x, ku32(0x7FFF_FFFF));
        self.bvh_cmp(writer, OP_U_GREATER_THAN, abs, ku32(0x7F80_0000))
    }

    fn bvh_is_inf(&self, writer: &mut Writer, x: u32) -> u32 {
        let ku32 = |v: u32| self.u32_constants[&v];
        let abs = self.bvh_u32(writer, OP_BITWISE_AND, x, ku32(0x7FFF_FFFF));
        self.bvh_cmp(writer, OP_I_EQUAL, abs, ku32(0x7F80_0000))
    }

    fn bvh_classify(&self, writer: &mut Writer, x: u32) -> F32Class {
        let ku32 = |v: u32| self.u32_constants[&v];
        let abs = self.bvh_u32(writer, OP_BITWISE_AND, x, ku32(0x7FFF_FFFF));
        let exp = self.bvh_u32(writer, OP_SHIFT_RIGHT_LOGICAL, abs, ku32(23));
        F32Class {
            exp,
            sign: self.bvh_u32(writer, OP_BITWISE_AND, x, ku32(0x8000_0000)),
            is_nan: self.bvh_cmp(writer, OP_U_GREATER_THAN, abs, ku32(0x7F80_0000)),
            is_inf: self.bvh_cmp(writer, OP_I_EQUAL, abs, ku32(0x7F80_0000)),
            is_zero: self.bvh_cmp(writer, OP_I_EQUAL, exp, ku32(0)),
        }
    }

    pub(super) fn bvh_canon(&self, writer: &mut Writer, x: u32) -> u32 {
        let ku32 = |v: u32| self.u32_constants[&v];
        let exp_masked = self.bvh_u32(writer, OP_BITWISE_AND, x, ku32(0x7F80_0000));
        let is_zero = self.bvh_cmp(writer, OP_I_EQUAL, exp_masked, ku32(0));
        self.bvh_sel(writer, self.u32_type, is_zero, ku32(0), x)
    }

    pub(super) fn bvh_is_non_finite(&self, writer: &mut Writer, x: u32) -> u32 {
        let ku32 = |v: u32| self.u32_constants[&v];
        let abs = self.bvh_u32(writer, OP_BITWISE_AND, x, ku32(0x7FFF_FFFF));
        self.bvh_cmp(writer, OP_U_GREATER_THAN_EQUAL, abs, ku32(0x7F80_0000))
    }

    pub(super) fn bvh_is_zero(&self, writer: &mut Writer, x: u32) -> u32 {
        let ku32 = |v: u32| self.u32_constants[&v];
        let exp = self.bvh_u32(writer, OP_BITWISE_AND, x, ku32(0x7F80_0000));
        self.bvh_cmp(writer, OP_I_EQUAL, exp, ku32(0))
    }

    pub(super) fn bvh_key(&self, writer: &mut Writer, c: u32) -> u32 {
        let ku32 = |v: u32| self.u32_constants[&v];
        if self.bvh_float_mode == BvhFloatMode::NativeFloatPreserve {
            // Step 5: 3-op branchless IEEE-754 order-preserving key:
            // negative -> c ^ 0xFFFF_FFFF (~c), non-negative -> c ^ 0x8000_0000.
            let sign_mask = self.bvh_u32(writer, OP_SHIFT_RIGHT_ARITHMETIC, c, ku32(31));
            let xor_mask = self.bvh_u32(writer, OP_BITWISE_OR, sign_mask, ku32(0x8000_0000));
            return self.bvh_u32(writer, OP_BITWISE_XOR, c, xor_mask);
        }
        let sign = self.bvh_u32(writer, OP_BITWISE_AND, c, ku32(0x8000_0000));
        let is_neg = self.bvh_cmp(writer, OP_I_NOT_EQUAL, sign, ku32(0));
        let neg_k = writer.id();
        writer.op(OP_NOT, &[self.u32_type, neg_k, c]);
        let pos_k = self.bvh_u32(writer, OP_BITWISE_OR, c, ku32(0x8000_0000));
        self.bvh_sel(writer, self.u32_type, is_neg, neg_k, pos_k)
    }

    /// Dispatch `add(a, b)` according to [`BvhFloatMode`].
    pub(super) fn bvh_fadd(&self, writer: &mut Writer, a: u32, b: u32, nc_id: u32) -> u32 {
        match self.bvh_float_mode {
            BvhFloatMode::CheckedPortable => self.bvh_checked_add(writer, a, b, nc_id),
            BvhFloatMode::NativeFloatPreserve => {
                let fa = self.bvh_bitcast(writer, self.f32_type, a);
                let fb = self.bvh_bitcast(writer, self.f32_type, b);
                writer.op(OP_FADD, &[self.f32_type, nc_id, fa, fb]);
                self.bvh_bitcast(writer, self.u32_type, nc_id)
            }
        }
    }

    /// Dispatch `sub(a, b)` according to [`BvhFloatMode`].
    pub(super) fn bvh_fsub(&self, writer: &mut Writer, a: u32, b: u32, nc_id: u32) -> u32 {
        match self.bvh_float_mode {
            BvhFloatMode::CheckedPortable => self.bvh_checked_sub(writer, a, b, nc_id),
            BvhFloatMode::NativeFloatPreserve => {
                let fa = self.bvh_bitcast(writer, self.f32_type, a);
                let fb = self.bvh_bitcast(writer, self.f32_type, b);
                writer.op(OP_FSUB, &[self.f32_type, nc_id, fa, fb]);
                self.bvh_bitcast(writer, self.u32_type, nc_id)
            }
        }
    }

    /// Dispatch `mul(a, b)` according to [`BvhFloatMode`].
    pub(super) fn bvh_fmul(&self, writer: &mut Writer, a: u32, b: u32, nc_id: u32) -> u32 {
        match self.bvh_float_mode {
            BvhFloatMode::CheckedPortable => self.bvh_checked_mul(writer, a, b, nc_id),
            BvhFloatMode::NativeFloatPreserve => {
                let fa = self.bvh_bitcast(writer, self.f32_type, a);
                let fb = self.bvh_bitcast(writer, self.f32_type, b);
                writer.op(OP_FMUL, &[self.f32_type, nc_id, fa, fb]);
                self.bvh_bitcast(writer, self.u32_type, nc_id)
            }
        }
    }

    /// Canonicalize `-0.0`/subnormal (`+0.0`) and NaN (`0x7FC0_0000`) on final
    /// `NativeFloatPreserve` triangle outputs so sign/zero tests and miss words
    /// stay deterministic across FTZ and non-FTZ implementations.
    pub(super) fn bvh_native_post(&self, writer: &mut Writer, x: u32) -> u32 {
        let c = self.bvh_canon(writer, x);
        let is_nan = self.bvh_is_nan(writer, c);
        self.bvh_sel(
            writer,
            self.u32_type,
            is_nan,
            self.u32_constants[&0x7FC0_0000],
            c,
        )
    }

    /// RFC 0017 §5.6 checked `sub(a, b) = add(a, b ^ 0x8000_0000)`.
    pub(super) fn bvh_checked_sub(&self, writer: &mut Writer, a: u32, b: u32, nc_id: u32) -> u32 {
        let neg_b = self.bvh_u32(writer, OP_BITWISE_XOR, b, self.u32_constants[&0x8000_0000]);
        self.bvh_checked_add(writer, a, neg_b, nc_id)
    }

    /// RFC 0017 §5.6 checked `add(a, b)`.
    pub(super) fn bvh_checked_add(&self, writer: &mut Writer, a: u32, b: u32, nc_id: u32) -> u32 {
        let ku32 = |v: u32| self.u32_constants[&v];
        let (u32_ty, f32_ty) = (self.u32_type, self.f32_type);
        let (ca, cb) = (self.bvh_classify(writer, a), self.bvh_classify(writer, b));

        let any_nan = self.bvh_bool(writer, OP_LOGICAL_OR, ca.is_nan, cb.is_nan);
        let both_inf = self.bvh_bool(writer, OP_LOGICAL_AND, ca.is_inf, cb.is_inf);
        let any_inf = self.bvh_bool(writer, OP_LOGICAL_OR, ca.is_inf, cb.is_inf);
        let both_zero = self.bvh_bool(writer, OP_LOGICAL_AND, ca.is_zero, cb.is_zero);
        let any_zero = self.bvh_bool(writer, OP_LOGICAL_OR, ca.is_zero, cb.is_zero);
        let a_range = self.bvh_cmp(writer, OP_U_GREATER_THAN_EQUAL, ca.exp, ku32(253));
        let b_range = self.bvh_cmp(writer, OP_U_GREATER_THAN_EQUAL, cb.exp, ku32(253));
        let any_range = self.bvh_bool(writer, OP_LOGICAL_OR, a_range, b_range);

        let sp0 = self.bvh_bool(writer, OP_LOGICAL_OR, any_nan, any_inf);
        let sp1 = self.bvh_bool(writer, OP_LOGICAL_OR, any_zero, any_range);
        let not_row7 = self.bvh_bool(writer, OP_LOGICAL_OR, sp0, sp1);
        let is_row7 = self.bvh_not(writer, not_row7);

        let safe_a_u = self.bvh_sel(writer, u32_ty, is_row7, a, ku32(0));
        let safe_b_u = self.bvh_sel(writer, u32_ty, is_row7, b, ku32(0));
        let safe_a = self.bvh_bitcast(writer, f32_ty, safe_a_u);
        let safe_b = self.bvh_bitcast(writer, f32_ty, safe_b_u);
        writer.op(OP_FADD, &[f32_ty, nc_id, safe_a, safe_b]);
        let sum_bits = self.bvh_bitcast(writer, u32_ty, nc_id);
        let row7 = self.bvh_canon(writer, sum_bits);

        let b_gt_a = self.bvh_cmp(writer, OP_U_GREATER_THAN, cb.exp, ca.exp);
        let r6_sign = self.bvh_sel(writer, u32_ty, b_gt_a, cb.sign, ca.sign);
        let row6 = self.bvh_u32(writer, OP_BITWISE_OR, r6_sign, ku32(0x7F80_0000));
        let row5 = self.bvh_sel(writer, u32_ty, ca.is_zero, b, a);
        let row3 = self.bvh_sel(writer, u32_ty, ca.is_inf, a, b);
        let same_sign = self.bvh_cmp(writer, OP_I_EQUAL, ca.sign, cb.sign);
        let row2 = self.bvh_sel(writer, u32_ty, same_sign, a, ku32(0x7FC0_0000));

        let r = self.bvh_sel(writer, u32_ty, any_range, row6, row7);
        let r = self.bvh_sel(writer, u32_ty, any_zero, row5, r);
        let r = self.bvh_sel(writer, u32_ty, both_zero, ku32(0), r);
        let r = self.bvh_sel(writer, u32_ty, any_inf, row3, r);
        let r = self.bvh_sel(writer, u32_ty, both_inf, row2, r);
        self.bvh_sel(writer, u32_ty, any_nan, ku32(0x7FC0_0000), r)
    }

    /// RFC 0017 §5.6 checked `mul(a, b)`.
    pub(super) fn bvh_checked_mul(&self, writer: &mut Writer, a: u32, b: u32, nc_id: u32) -> u32 {
        let ku32 = |v: u32| self.u32_constants[&v];
        let (u32_ty, f32_ty) = (self.u32_type, self.f32_type);
        let (ca, cb) = (self.bvh_classify(writer, a), self.bvh_classify(writer, b));

        let xor_ab = self.bvh_u32(writer, OP_BITWISE_XOR, a, b);
        let sign = self.bvh_u32(writer, OP_BITWISE_AND, xor_ab, ku32(0x8000_0000));
        let signed_inf = self.bvh_u32(writer, OP_BITWISE_OR, sign, ku32(0x7F80_0000));

        let any_nan = self.bvh_bool(writer, OP_LOGICAL_OR, ca.is_nan, cb.is_nan);
        let z_i = self.bvh_bool(writer, OP_LOGICAL_AND, ca.is_zero, cb.is_inf);
        let i_z = self.bvh_bool(writer, OP_LOGICAL_AND, ca.is_inf, cb.is_zero);
        let zero_x_inf = self.bvh_bool(writer, OP_LOGICAL_OR, z_i, i_z);
        let any_inf = self.bvh_bool(writer, OP_LOGICAL_OR, ca.is_inf, cb.is_inf);
        let any_zero = self.bvh_bool(writer, OP_LOGICAL_OR, ca.is_zero, cb.is_zero);

        let exp_sum = self.bvh_u32(writer, OP_IADD, ca.exp, cb.exp);
        let overflow = self.bvh_cmp(writer, OP_U_GREATER_THAN_EQUAL, exp_sum, ku32(381));
        let underflow = self.bvh_cmp(writer, OP_U_LESS_THAN_EQUAL, exp_sum, ku32(127));

        let sp0 = self.bvh_bool(writer, OP_LOGICAL_OR, any_nan, any_inf);
        let sp1 = self.bvh_bool(writer, OP_LOGICAL_OR, any_zero, overflow);
        let sp2 = self.bvh_bool(writer, OP_LOGICAL_OR, sp0, sp1);
        let not_row7 = self.bvh_bool(writer, OP_LOGICAL_OR, sp2, underflow);
        let is_row7 = self.bvh_not(writer, not_row7);

        let safe_a_u = self.bvh_sel(writer, u32_ty, is_row7, a, ku32(0x3F80_0000));
        let safe_b_u = self.bvh_sel(writer, u32_ty, is_row7, b, ku32(0x3F80_0000));
        let safe_a = self.bvh_bitcast(writer, f32_ty, safe_a_u);
        let safe_b = self.bvh_bitcast(writer, f32_ty, safe_b_u);
        writer.op(OP_FMUL, &[f32_ty, nc_id, safe_a, safe_b]);
        let prod_bits = self.bvh_bitcast(writer, u32_ty, nc_id);

        let r = self.bvh_sel(writer, u32_ty, underflow, ku32(0), prod_bits);
        let r = self.bvh_sel(writer, u32_ty, overflow, signed_inf, r);
        let r = self.bvh_sel(writer, u32_ty, any_zero, ku32(0), r);
        let r = self.bvh_sel(writer, u32_ty, any_inf, signed_inf, r);
        let r = self.bvh_sel(writer, u32_ty, zero_x_inf, ku32(0x7FC0_0000), r);
        self.bvh_sel(writer, u32_ty, any_nan, ku32(0x7FC0_0000), r)
    }
}
