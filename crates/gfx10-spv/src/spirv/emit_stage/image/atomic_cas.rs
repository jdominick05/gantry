//! Portable CAS-loop helpers for `image_atomic_{inc,dec,fcmpswap,fmin,fmax}`
//! (32-bit `R32ui` and 64-bit `R64ui`).
//!
//! Lowered via `OpImageTexelPointer`, `OpAtomicLoad`, and
//! `OpAtomicCompareExchange` in a single-header structured SPIR-V loop using
//! bit-level integer IEEE-754 comparisons on `u32`/`u64`. This keeps 32-bit
//! float and wrap atomics on core Vulkan 1.3 and 64-bit forms on the already
//! queried `Int64Atomics` + `Int64ImageEXT` path without requiring `Float64`
//! or `VK_EXT_shader_atomic_float*`.
//!
//! Semantics per AMD "RDNA 2" ISA Reference Guide §12.16:
//! - `IMAGE_ATOMIC_INC`: `new = (old >= limit) ? 0 : old + 1` (unsigned)
//! - `IMAGE_ATOMIC_DEC`: `new = (old == 0 || old > limit) ? limit : old - 1` (unsigned)
//! - `IMAGE_ATOMIC_FCMPSWAP`: `new = (old == cmp) ? src : old` (IEEE-754 equality:
//!   `-0.0 == +0.0`, `NaN != NaN`)
//! - `IMAGE_ATOMIC_FMIN`: `new = (src < old) ? src : old` (IEEE-754 ordered `<`)
//! - `IMAGE_ATOMIC_FMAX`: `new = (src > old) ? src : old` (IEEE-754 ordered `>`)

use super::*;

#[derive(Clone, Copy)]
pub(in crate::spirv::emit_stage) struct CasAtomicConsts {
    pub(in crate::spirv::emit_stage) zero_sample: u32,
    pub(in crate::spirv::emit_stage) zero: u32,
    pub(in crate::spirv::emit_stage) one: u32,
    pub(in crate::spirv::emit_stage) scope: u32,
    pub(in crate::spirv::emit_stage) semantics: u32,
    /// `(abs_mask, inf_bits, sign_bit)` of `val_type`, present for float ops.
    pub(in crate::spirv::emit_stage) float_bits: Option<(u32, u32, u32)>,
}

/// Emit one guarded CAS-loop storage-image atomic helper returning the pre-op
/// texel bits (or `consts.zero` when `allowed == false`).
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv::emit_stage) fn emit_image_cas_atomic_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    fn_control: u32,
    u32_type: u32,
    val_type: u32,
    coord_type: u32,
    bool_type: u32,
    element_ptr: u32,
    texel_ptr_type: u32,
    variable: u32,
    slot_param: u32,
    element_id: u32,
    consts: CasAtomicConsts,
    cas_op: ImageCasOp,
) {
    writer.op(
        OP_FUNCTION,
        &[val_type, function, fn_control, function_type],
    );
    let raw_slot = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u32_type, raw_slot]);
    let coord = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[coord_type, coord]);
    let value = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[val_type, value]);
    let compare = (cas_op == ImageCasOp::FCmpSwap).then(|| {
        let id = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[val_type, id]);
        id
    });
    let allowed = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[bool_type, allowed]);

    let entry = writer.id();
    writer.op(OP_LABEL, &[entry]);
    let operate = writer.id();
    let merge = writer.id();
    writer.op(OP_SELECTION_MERGE, &[merge, 0]);
    writer.op(OP_BRANCH_CONDITIONAL, &[allowed, operate, merge]);

    writer.op(OP_LABEL, &[operate]);
    writer.op(OP_COPY_OBJECT, &[u32_type, slot_param, raw_slot]);
    writer.op(
        OP_ACCESS_CHAIN,
        &[element_ptr, element_id, variable, slot_param],
    );
    let texel_ptr = writer.id();
    writer.op(
        OP_IMAGE_TEXEL_POINTER,
        &[
            texel_ptr_type,
            texel_ptr,
            element_id,
            coord,
            consts.zero_sample,
        ],
    );
    let init_old = writer.id();
    writer.op(
        OP_ATOMIC_LOAD,
        &[
            val_type,
            init_old,
            texel_ptr,
            consts.scope,
            consts.semantics,
        ],
    );
    let loop_header = writer.id();
    let loop_cont = writer.id();
    let loop_merge = writer.id();
    writer.op(OP_BRANCH, &[loop_header]);

    writer.op(OP_LABEL, &[loop_header]);
    let cur = writer.id();
    let prev = writer.id();
    writer.op(OP_PHI, &[val_type, cur, init_old, operate, prev, loop_cont]);

    let next = emit_cas_next(
        writer, val_type, bool_type, cur, value, compare, consts, cas_op,
    );

    writer.op(
        OP_ATOMIC_COMPARE_EXCHANGE,
        &[
            val_type,
            prev,
            texel_ptr,
            consts.scope,
            consts.semantics,
            consts.semantics,
            next,
            cur,
        ],
    );
    let done = writer.id();
    writer.op(OP_I_EQUAL, &[bool_type, done, prev, cur]);
    writer.op(OP_LOOP_MERGE, &[loop_merge, loop_cont, 0]);
    writer.op(OP_BRANCH_CONDITIONAL, &[done, loop_merge, loop_cont]);

    writer.op(OP_LABEL, &[loop_cont]);
    writer.op(OP_BRANCH, &[loop_header]);

    writer.op(OP_LABEL, &[loop_merge]);
    writer.op(OP_BRANCH, &[merge]);

    writer.op(OP_LABEL, &[merge]);
    let result = writer.id();
    writer.op(
        OP_PHI,
        &[val_type, result, cur, loop_merge, consts.zero, entry],
    );
    writer.op(OP_RETURN_VALUE, &[result]);
    writer.op(OP_FUNCTION_END, &[]);
}

#[allow(clippy::too_many_arguments)]
fn emit_cas_next(
    writer: &mut Writer,
    val_type: u32,
    bool_type: u32,
    cur: u32,
    value: u32,
    compare: Option<u32>,
    consts: CasAtomicConsts,
    cas_op: ImageCasOp,
) -> u32 {
    let op2 = |w: &mut Writer, opcode: u32, ty: u32, a: u32, b: u32| {
        let id = w.id();
        w.op(opcode, &[ty, id, a, b]);
        id
    };
    let select = |w: &mut Writer, cond: u32, t: u32, f: u32| {
        let id = w.id();
        w.op(OP_SELECT, &[val_type, id, cond, t, f]);
        id
    };
    match cas_op {
        ImageCasOp::Inc => {
            let wrap = op2(writer, OP_U_GREATER_THAN_EQUAL, bool_type, cur, value);
            let inc1 = op2(writer, OP_IADD, val_type, cur, consts.one);
            select(writer, wrap, consts.zero, inc1)
        }
        ImageCasOp::Dec => {
            let is_zero = op2(writer, OP_I_EQUAL, bool_type, cur, consts.zero);
            let gt = op2(writer, OP_U_GREATER_THAN, bool_type, cur, value);
            let wrap = op2(writer, OP_LOGICAL_OR, bool_type, is_zero, gt);
            let dec1 = op2(writer, OP_I_SUB, val_type, cur, consts.one);
            select(writer, wrap, value, dec1)
        }
        ImageCasOp::FCmpSwap => {
            let cmp = compare.expect("fcmpswap comparator");
            let (abs_mask, inf_bits, _) = consts.float_bits.expect("float bits");
            let cur_abs = op2(writer, OP_BITWISE_AND, val_type, cur, abs_mask);
            let cmp_abs = op2(writer, OP_BITWISE_AND, val_type, cmp, abs_mask);
            let cur_nan = op2(writer, OP_U_GREATER_THAN, bool_type, cur_abs, inf_bits);
            let cmp_nan = op2(writer, OP_U_GREATER_THAN, bool_type, cmp_abs, inf_bits);
            let any_nan = op2(writer, OP_LOGICAL_OR, bool_type, cur_nan, cmp_nan);
            let not_nan = writer.id();
            writer.op(OP_LOGICAL_NOT, &[bool_type, not_nan, any_nan]);
            let bits_eq = op2(writer, OP_I_EQUAL, bool_type, cur, cmp);
            let cur_zero = op2(writer, OP_I_EQUAL, bool_type, cur_abs, consts.zero);
            let cmp_zero = op2(writer, OP_I_EQUAL, bool_type, cmp_abs, consts.zero);
            let both_zero = op2(writer, OP_LOGICAL_AND, bool_type, cur_zero, cmp_zero);
            let val_eq = op2(writer, OP_LOGICAL_OR, bool_type, bits_eq, both_zero);
            let eq = op2(writer, OP_LOGICAL_AND, bool_type, not_nan, val_eq);
            select(writer, eq, value, cur)
        }
        ImageCasOp::FMin | ImageCasOp::FMax => {
            let (abs_mask, inf_bits, sign_bit) = consts.float_bits.expect("float bits");
            let src_abs = op2(writer, OP_BITWISE_AND, val_type, value, abs_mask);
            let cur_abs = op2(writer, OP_BITWISE_AND, val_type, cur, abs_mask);
            let src_nan = op2(writer, OP_U_GREATER_THAN, bool_type, src_abs, inf_bits);
            let cur_nan = op2(writer, OP_U_GREATER_THAN, bool_type, cur_abs, inf_bits);
            let any_nan = op2(writer, OP_LOGICAL_OR, bool_type, src_nan, cur_nan);
            let not_nan = writer.id();
            writer.op(OP_LOGICAL_NOT, &[bool_type, not_nan, any_nan]);

            let ord_key = |w: &mut Writer, x: u32, x_abs: u32| {
                let x_zero = op2(w, OP_I_EQUAL, bool_type, x_abs, consts.zero);
                let canon = select(w, x_zero, consts.zero, x);
                let sign = op2(w, OP_BITWISE_AND, val_type, canon, sign_bit);
                let neg = op2(w, OP_I_NOT_EQUAL, bool_type, sign, consts.zero);
                let inv = w.id();
                w.op(OP_NOT, &[val_type, inv, canon]);
                let pos = op2(w, OP_BITWISE_XOR, val_type, canon, sign_bit);
                select(w, neg, inv, pos)
            };
            let src_key = ord_key(writer, value, src_abs);
            let cur_key = ord_key(writer, cur, cur_abs);
            let cmp_op = if cas_op == ImageCasOp::FMin {
                OP_U_LESS_THAN
            } else {
                OP_U_GREATER_THAN
            };
            let ordered = op2(writer, cmp_op, bool_type, src_key, cur_key);
            let take = op2(writer, OP_LOGICAL_AND, bool_type, not_nan, ordered);
            select(writer, take, value, cur)
        }
    }
}
