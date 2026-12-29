//! Clean-room PC-relative analysis (`s_getpc_b64`, `s_setpc_b64`, and `.rodata`
//! scalar, V# buffer, and vector global memory loads).
//!
//! Tracks `s_getpc_b64` pointer pairs `(PcLo, PcHi)` across scalar/vector
//! copies, uniform phis, conditional selects, `v_readfirstlane_b32`, V#
//! high-word stride/flag packing (`s_or_b32`/`s_and_b32`/`s_andn2_b32`/
//! `s_bitset{0,1}_b32` preserving `[15:0]`), and 64-bit/non-wrapping offset
//! arithmetic (`s_add_u32`/`s_sub_u32`/`s_lshl{1..4}_add_u32` + `s_addc_u32`/
//! `s_subb_u32`, non-wrapping `s_add_i32`/`s_sub_i32`/`s_addk_i32`,
//! `v_{add,sub,subrev}_co[_ci]_u32`, and constant non-wrapping
//! `v_{add,sub,subrev}_nc_u32`/`v_lshl_add_u32`), enforces strict read-only /
//! non-code-aliasing / pointer-isolation invariants, and plans either
//! constant-folded static `.rodata` reads or a single trimmed
//! `StorageClass::Private` constant array for dynamic `.rodata` reads.

mod exec;
mod local_consts;
mod plan;
mod sentinel;
mod validate;

use crate::ir::Value;
use exec::ExecState;
#[cfg(test)]
pub(super) use exec::{block_has_nonempty_exec_for_test, inst_has_nonempty_exec_for_test};
pub(super) use plan::smem_load_dwords;
use std::collections::{HashMap, HashSet};

/// Maximum dynamic `.rodata` table size in dwords (SPIR-V 1.6 limits single
/// `OpConstantComposite` instruction word count to 65535).
pub(super) const MAX_RODATA_DWORDS: u32 = 16384;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PcVal {
    Top,
    PcLo {
        exact_lo: Option<u32>,
        base_delta: Option<i64>,
        has_dyn: bool,
        island: Option<(u32, u32)>,
    },
    PcHi {
        exact_hi: Option<u32>,
        vsharp_flags: bool,
    },
    Bottom,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum SmemPcLoad {
    Static {
        addr: usize,
        dwords: usize,
    },
    Dynamic {
        island: (u32, u32),
        dwords: usize,
        imm: i32,
    },
}

#[derive(Default)]
pub(super) struct PcRelPlan {
    wave64: bool,
    code_intervals: Vec<(usize, usize)>,
    islands: Vec<(u32, u32)>,
    values: HashMap<Value, PcVal>,
    mixed_phis: HashSet<Value>,
    used_vgpr_pc: HashSet<Value>,
    dead_pc_old_dst: HashMap<(usize, usize, u8), Option<Value>>,
    disjoint_mixed_phis: HashMap<Value, HashMap<Value, Value>>,
    guarded_rfl_sites: HashSet<(usize, usize)>,
    vgpr_write_exec: HashMap<Value, ExecState>,
    exec_sub_of: HashMap<Value, HashSet<Value>>,
    exec_alias: HashMap<Value, Value>,
    smem_loads: HashMap<(usize, usize), SmemPcLoad>,
    sbuf_loads: HashMap<(usize, usize), (u32, u32)>,
    mubuf_loads: HashMap<(usize, usize), (u32, u32)>,
    global_loads: HashMap<(usize, usize), (u32, u32)>,
    rodata_span: Option<(u32, u32)>,
}
