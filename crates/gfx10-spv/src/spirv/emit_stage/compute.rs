//! Compute stage entry points (`emit_compute`, `emit_compute_with_lds`,
//! `emit_compute_root`, `emit_compute_with_initial_round`) delegating to the
//! stage-neutral emitter.
use super::{
    ParamWidths, RootMode, StageConfig, VertexOptions, emit_stage, emit_stage_with_options,
};
use crate::ShaderError;
use crate::io::Io;
use crate::ir::Program;
use crate::spirv::{RootBlock, SgprBinding, SpirvModule, StageRoot};

/// Emit a compute SPIR-V module using legacy `s0..s{push_dwords-1}` push
/// constants and no LDS allocation.
pub fn emit_compute(
    program: &Program,
    io: &Io,
    push_dwords: u32,
    local_size: [u32; 3],
) -> Result<SpirvModule, ShaderError> {
    emit_compute_with_lds(program, io, push_dwords, local_size, 0)
}

/// S7a: the same translation with the program's LDS allocation.
///
/// `lds_bytes` is the console's per-workgroup allocation (RFC 0007 section
/// 5.2). A program with a `ds_*` load/store but no allocation is refused
/// ("lds size"), as is an allocation above the console's 64 KiB cap; a
/// program with no LDS instruction declares no array and reports
/// `lds_array_bytes == 0` even when the console allocated space. The array is
/// `[ceil(lds_bytes / 4) x u32]` in Workgroup storage, one per workgroup, with
/// no initializer and no descriptor binding. Every dword access is
/// bounds-guarded at run time and performed inside a helper, and its index is
/// `(vaddr + imm) >> 2` for the single-address forms and
/// `(vaddr >> 2) + offset` for the pair forms (RFC 0007 section 5.3).
/// An `s_barrier` is not an LDS access: a barrier-only program emits its
/// `OpControlBarrier` and declares no array, even when `lds_bytes` is nonzero.
pub fn emit_compute_with_lds(
    program: &Program,
    io: &Io,
    push_dwords: u32,
    local_size: [u32; 3],
    lds_bytes: u32,
) -> Result<SpirvModule, ShaderError> {
    emit_stage(
        program,
        io,
        RootMode::Legacy(push_dwords),
        StageConfig::Compute {
            local_size,
            lds_bytes,
        },
    )
}

/// [`emit_compute_with_lds`] with the caller's initial double/half round
/// mode (#371): the MODE register's `FP_ROUND[3:2]` value at wave launch
/// (RDNA2 section 3.12.1, Table 6, from the launch registers this crate does
/// not otherwise carry), 0 = nearest even (the default every other entry
/// point uses), 1 = +infinity, 2 = -infinity, 3 = toward zero. An affected
/// double/half operation (see `spirv/setreg.rs`) under any other tracked
/// state is refused as `fp round mode`; a mode above 3 is
/// `ShaderError::Malformed("initial fp round mode")`.
#[allow(clippy::too_many_arguments)]
pub fn emit_compute_with_initial_round(
    program: &Program,
    io: &Io,
    push_dwords: u32,
    local_size: [u32; 3],
    lds_bytes: u32,
    initial_half_round: u8,
) -> Result<SpirvModule, ShaderError> {
    emit_stage_with_options(
        program,
        io,
        RootMode::Legacy(push_dwords),
        StageConfig::Compute {
            local_size,
            lds_bytes,
        },
        VertexOptions::default(),
        &ParamWidths::default(),
        initial_half_round,
    )
}

/// RFC 0008 compute emission with an explicit typed push-constant [`RootBlock`]
/// and user-SGPR [`SgprBinding`]s.
pub fn emit_compute_root(
    program: &Program,
    io: &Io,
    root: &RootBlock,
    bindings: &[(u8, SgprBinding)],
    local_size: [u32; 3],
    lds_bytes: u32,
) -> Result<SpirvModule, ShaderError> {
    emit_stage(
        program,
        io,
        RootMode::Root(StageRoot {
            block: root,
            bindings,
        }),
        StageConfig::Compute {
            local_size,
            lds_bytes,
        },
    )
}
