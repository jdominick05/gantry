//! One-to-one SSA form of a native program (decision 0003, step 1).
//!
//! Every machine instruction becomes one [`Inst`], except scheduling-only
//! ones (`s_nop`, `s_waitcnt_vmcnt`, `s_waitcnt_expcnt`, `s_waitcnt_depctr`,
//! `s_inst_prefetch`...) and redundant conditional branches. `s_waitcnt_vscnt`,
//! `s_waitcnt` with `lgkmcnt < 63`, and non-trivial `s_waitcnt_lgkmcnt` waits
//! are retained with empty register effects for ordering barriers.
//! Each register dword is a variable: a read names the [`Value`] it sees, a
//! write defines a new one, and [`Phi`]s merge values where control flow
//! joins. Nothing is raised: an instruction keeps its opcode and decoded
//! fields, so its exact semantics stay with it.
//!
//! Implicit operands are explicit: SCC, M0, and EXEC, which every vector
//! instruction reads. A write to a VGPR also reads the register's old value,
//! because lanes disabled in EXEC keep it.
//!
//! M0-relative VGPR access (`v_movrels/d/sd_b32`, `v_swaprel_b32`) names its
//! operand's whole possible range: from the encoded register up to the
//! program's VGPR count, all read (and all written, for a destination).

mod build;
mod cfg;
mod effects;
mod types;
mod wait;

#[cfg(test)]
mod tests;

pub use build::build;
pub(crate) use cfg::{idoms, reverse_postorder};
#[allow(unused_imports)]
pub(crate) use cfg::{
    irreducible_edge, split_shared_loop_exits, split_shared_selection_guards, thread_edges,
    without_early_outs, without_skips,
};
pub(crate) use effects::operand_reads;
pub(crate) use wait::coherent_wait_loads;
pub use types::{Block, EXEC, Exit, Inst, M0, PARKED, Phi, Program, Reg, VCC, Value};
