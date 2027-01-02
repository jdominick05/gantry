//! Legacy float helpers: denormal flushing and legacy multiply/multiply-add.
use super::legacy_form;
use super::*;

pub(in crate::spirv::emit_stage) fn uses_legacy_mul(name: &str) -> bool {
    name == "v_mul_legacy_f32"
}

pub(in crate::spirv::emit_stage) fn uses_legacy_fma(name: &str) -> bool {
    matches!(name, "v_fma_legacy_f32" | "v_fmac_legacy_f32")
}

pub(in crate::spirv::emit_stage) fn uses_flush_denormal(name: &str) -> bool {
    uses_legacy_mul(name)
        || uses_legacy_fma(name)
        || matches!(
            name,
            "v_mad_f32"
                | "v_madmk_f32"
                | "v_madak_f32"
                | "v_mac_f32"
                | "v_rcp_f32"
                | "v_rcp_iflag_f32"
        )
}

/// Shared module-level helper: `f32 flush_denormal(f32 x)`.
///
/// `abs(x) < 2^-126` is true for a denormal and for either zero, and false
/// for a normal, an infinity and a NaN. A zero maps to itself once the sign
/// is rebuilt from the bit pattern, so the test needs no case for it.
/// Comparing the absolute value is safe whether the device keeps denormals
/// or flushes them: in both cases the test is true for them.
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv::emit_stage) fn flush_denormal_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    fn_control: u32,
    f32_type: u32,
    u32_type: u32,
    bool_type: u32,
    glsl: u32,
    min_normal: u32,
    sign_bit: u32,
) {
    writer.op(
        OP_FUNCTION,
        &[f32_type, function, fn_control, function_type],
    );
    let x = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[f32_type, x]);

    let entry = writer.id();
    writer.op(OP_LABEL, &[entry]);
    // GLSL FAbs=4.
    let abs = writer.id();
    writer.op(OP_EXT_INST, &[f32_type, abs, glsl, 4, x]);
    let denormal = writer.id();
    writer.op(OP_F_ORD_LESS_THAN, &[bool_type, denormal, abs, min_normal]);
    let bits = writer.id();
    writer.op(OP_BITCAST, &[u32_type, bits, x]);
    let sign = writer.id();
    writer.op(OP_BITWISE_AND, &[u32_type, sign, bits, sign_bit]);
    let flushed = writer.id();
    writer.op(OP_SELECT, &[u32_type, flushed, denormal, sign, bits]);
    let result = writer.id();
    writer.op(OP_BITCAST, &[f32_type, result, flushed]);
    writer.op(OP_RETURN_VALUE, &[result]);
    writer.op(OP_FUNCTION_END, &[]);
}

/// Shared module-level helper: `f32 legacy_mul(f32 left, f32 right)`.
///
/// Under `Software` (`flush_denormal_fn = Some(fn)`): checks whether either
/// operand is zero or denormal (`(bits & ABS_MASK) < MIN_NORMAL`) and returns
/// `+0.0` in that case; otherwise both operands are already normal/Inf/NaN, so
/// it multiplies directly into `product_id` (decorated `NoContraction` in the
/// header so a driver cannot fuse or re-associate across it) and flushes a
/// denormal product — avoiding two redundant operand `flush_denormal` calls.
///
/// Under `HardwareFtz32` (`flush_denormal_fn = None`, `f32_zero = Some(+0.0)`):
/// `OpExecutionMode DenormFlushToZero 32` flushes, and the zero test is written
/// with float compares, which a driver can fold into its own legacy multiply
/// (see [`legacy_form::hardware_body`]). A denormal operand compares equal to
/// zero there only if the device flushes compare operands, which the execution
/// mode allows but does not require.
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv::emit_stage) fn legacy_mul_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    fn_control: u32,
    f32_type: u32,
    u32_type: u32,
    bool_type: u32,
    flush_denormal_fn: Option<u32>,
    product_id: u32,
    abs_mask: u32,
    min_normal_u32: Option<u32>,
    f32_zero: Option<u32>,
    zero: u32,
) {
    writer.op(
        OP_FUNCTION,
        &[f32_type, function, fn_control, function_type],
    );
    let left_in = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[f32_type, left_in]);
    let right_in = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[f32_type, right_in]);

    let entry = writer.id();
    writer.op(OP_LABEL, &[entry]);
    let out = if let Some(flush_fn) = flush_denormal_fn {
        let min_normal = min_normal_u32.expect("MIN_NORMAL u32 constant for Software legacy_mul");
        let left_bits = writer.id();
        writer.op(OP_BITCAST, &[u32_type, left_bits, left_in]);
        let left_abs = writer.id();
        writer.op(OP_BITWISE_AND, &[u32_type, left_abs, left_bits, abs_mask]);
        let left_zero = writer.id();
        writer.op(OP_U_LESS_THAN, &[bool_type, left_zero, left_abs, min_normal]);
        let right_bits = writer.id();
        writer.op(OP_BITCAST, &[u32_type, right_bits, right_in]);
        let right_abs = writer.id();
        writer.op(OP_BITWISE_AND, &[u32_type, right_abs, right_bits, abs_mask]);
        let right_zero = writer.id();
        writer.op(
            OP_U_LESS_THAN,
            &[bool_type, right_zero, right_abs, min_normal],
        );
        let any_zero = writer.id();
        writer.op(OP_LOGICAL_OR, &[bool_type, any_zero, left_zero, right_zero]);
        writer.op(OP_FMUL, &[f32_type, product_id, left_in, right_in]);
        let flushed = writer.id();
        writer.op(OP_FUNCTION_CALL, &[f32_type, flushed, flush_fn, product_id]);
        let flushed_bits = writer.id();
        writer.op(OP_BITCAST, &[u32_type, flushed_bits, flushed]);
        let res_bits = writer.id();
        writer.op(
            OP_SELECT,
            &[u32_type, res_bits, any_zero, zero, flushed_bits],
        );
        let out = writer.id();
        writer.op(OP_BITCAST, &[f32_type, out, res_bits]);
        out
    } else {
        let f32_zero = f32_zero.expect("+0.0 f32 constant for HardwareFtz32");
        legacy_form::hardware_body(
            writer, f32_type, u32_type, bool_type, f32_zero, zero, left_in, right_in, product_id,
        )
    };
    writer.op(OP_RETURN_VALUE, &[out]);
    writer.op(OP_FUNCTION_END, &[]);
}

impl StageEmit<'_> {
    /// Flush a denormal to signed zero the way the legacy float ops do.
    ///
    /// `abs(x) < 2^-126` is true for a denormal and for either zero, and
    /// false for a normal, an infinity and a NaN. A zero maps to itself once
    /// the sign is rebuilt from the bit pattern, so the test needs no case
    /// for it. Comparing the absolute value is safe whether the device keeps
    /// denormals or flushes them: in both cases the test is true for them.
    pub(super) fn flush_denormal(
        &self,
        writer: &mut Writer,
        id: u32,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let flushed = writer.id();
        self.flush_denormal_to(writer, id, flushed, offset)?;
        Ok(flushed)
    }

    /// [`Self::flush_denormal`] into an id the caller already has.
    pub(super) fn flush_denormal_to(
        &self,
        writer: &mut Writer,
        id: u32,
        target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let helper = self.flush_denormal_fn.ok_or(ShaderError::Unsupported {
            offset,
            what: "flush denormal helper",
        })?;
        writer.op(OP_FUNCTION_CALL, &[self.f32_type, target, helper, id]);
        Ok(())
    }

    /// Legacy f32 multiply (`v_mul_legacy_f32`): calls the shared `legacy_mul`
    /// helper.
    pub(super) fn emit_legacy_mul(
        &self,
        writer: &mut Writer,
        left: u32,
        right: u32,
        target: Option<u32>,
        offset: usize,
    ) -> Result<u32, ShaderError> {
        let helper = self.legacy_mul_fn.ok_or(ShaderError::Unsupported {
            offset,
            what: "legacy mul helper",
        })?;
        let out = target.unwrap_or_else(|| writer.id());
        writer.op(OP_FUNCTION_CALL, &[self.f32_type, out, helper, left, right]);
        Ok(out)
    }

    /// Legacy f32 fused multiply-add (`v_fma_legacy_f32`, `v_fmac_legacy_f32`,
    /// AMD RDNA 2 ISA Reference Guide sections 12.7 and 12.12): single-rounding
    /// `GLSL.std.450 Fma` with the DX9 zero rule (`±0.0 * anything = +0.0`, so
    /// `±0.0 * x + c = +0.0 + c`, including `+0.0 + (-0.0) = +0.0`). Denormals
    /// are flushed under both `Software` and `HardwareFtz32`.
    pub(in crate::spirv::emit_stage) fn emit_legacy_fma(
        &self,
        writer: &mut Writer,
        left: u32,
        right: u32,
        addend: u32,
        target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        let fzero = self.constant(Ty::F32, 0.0f32.to_bits(), offset)?;
        let (left, right, addend, any_zero) = if self.hw_ftz32 {
            // As in the legacy multiply: the flush mode makes these true for a denormal too.
            let l_zero = writer.id();
            writer.op(OP_F_ORD_EQUAL, &[self.bool_type, l_zero, left, fzero]);
            let r_zero = writer.id();
            writer.op(OP_F_ORD_EQUAL, &[self.bool_type, r_zero, right, fzero]);
            let any_zero = writer.id();
            writer.op(OP_LOGICAL_OR, &[self.bool_type, any_zero, l_zero, r_zero]);
            (left, right, addend, any_zero)
        } else {
            let abs_mask = self.constant(Ty::U32, ABS_MASK, offset)?;
            let l = self.flush_denormal(writer, left, offset)?;
            let r = self.flush_denormal(writer, right, offset)?;
            let c = self.flush_denormal(writer, addend, offset)?;
            let l_bits = writer.id();
            writer.op(OP_BITCAST, &[self.u32_type, l_bits, l]);
            let l_abs = writer.id();
            writer.op(OP_BITWISE_AND, &[self.u32_type, l_abs, l_bits, abs_mask]);
            let l_zero = writer.id();
            writer.op(OP_I_EQUAL, &[self.bool_type, l_zero, l_abs, self.zero]);
            let r_bits = writer.id();
            writer.op(OP_BITCAST, &[self.u32_type, r_bits, r]);
            let r_abs = writer.id();
            writer.op(OP_BITWISE_AND, &[self.u32_type, r_abs, r_bits, abs_mask]);
            let r_zero = writer.id();
            writer.op(OP_I_EQUAL, &[self.bool_type, r_zero, r_abs, self.zero]);
            let any_zero = writer.id();
            writer.op(OP_LOGICAL_OR, &[self.bool_type, any_zero, l_zero, r_zero]);
            (l, r, c, any_zero)
        };
        let a = writer.id();
        writer.op(OP_SELECT, &[self.f32_type, a, any_zero, fzero, left]);
        let b = writer.id();
        writer.op(OP_SELECT, &[self.f32_type, b, any_zero, fzero, right]);
        if self.hw_ftz32 {
            writer.op(
                OP_EXT_INST,
                &[self.f32_type, target, self.glsl, 50, a, b, addend],
            );
            Ok(())
        } else {
            let fma = writer.id();
            writer.op(
                OP_EXT_INST,
                &[self.f32_type, fma, self.glsl, 50, a, b, addend],
            );
            self.flush_denormal_to(writer, fma, target, offset)
        }
    }

    /// The legacy multiply-add: flush its three operands, round the product,
    /// flush it, add, and flush the sum. `product` and `sum` are the ids the
    /// annotation section decorated `NoContraction`; the final (flushed) sum
    /// is written to `target`.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::spirv::emit_stage) fn legacy_mad(
        &self,
        writer: &mut Writer,
        left: u32,
        right: u32,
        addend: u32,
        product: u32,
        sum: u32,
        target: u32,
        offset: usize,
    ) -> Result<(), ShaderError> {
        if self.hw_ftz32 {
            writer.op(OP_FMUL, &[self.f32_type, product, left, right]);
            writer.op(OP_FADD, &[self.f32_type, sum, product, addend]);
            writer.op(OP_COPY_OBJECT, &[self.f32_type, target, sum]);
            return Ok(());
        }
        let left = self.flush_denormal(writer, left, offset)?;
        let right = self.flush_denormal(writer, right, offset)?;
        let addend = self.flush_denormal(writer, addend, offset)?;
        writer.op(OP_FMUL, &[self.f32_type, product, left, right]);
        let rounded = self.flush_denormal(writer, product, offset)?;
        writer.op(OP_FADD, &[self.f32_type, sum, rounded, addend]);
        self.flush_denormal_to(writer, sum, target, offset)
    }
}
