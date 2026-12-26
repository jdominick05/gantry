//! GFX10.3 (RDNA2) machine code to SPIR-V.
//!
//! The decoder ([`gfx10`]) turns machine words into instructions, [`ir`] builds
//! an SSA program from them, [`io`] describes what registers and exports mean,
//! and [`spirv`] emits a SPIR-V module. The opcode tables span the GFX10
//! family; the emitter targets the console's GFX10.3 ISA.
//!
//! The IR keeps helpers for I/O raising even though the current emitter does
//! not use all of them; they are allowed to be unused here.
#![allow(dead_code)]

pub mod gfx10;
pub mod io;
pub mod ir;
pub mod spirv;
pub(crate) mod cfg;

pub use spirv::{
    ColorOutputKind, HelperLanePolicy, PosChannel, PosSemantic, PositionOutputs, SPIRV_BVH_EPOCH,
    SPIRV_COMPILER_EPOCH,
};

/// A site is (block, instruction index) inside a program.
pub type Site = (usize, usize);

/// What a semantic is, as the stage data names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Usage {
    Generic,
    ClipDistance,
    Other(u8),
}

/// Valid code the translator cannot handle yet, or malformed input.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ShaderError {
    #[error("not a DXBC container")]
    NotDxbc,
    #[error("malformed shader: {0}")]
    Malformed(&'static str),
    #[error("GFX10 code at {offset:#x}: {reason}")]
    Isa { offset: usize, reason: &'static str },
    #[error("GFX10 code at {offset:#x}: {what} is not supported")]
    Unsupported { offset: usize, what: &'static str },
}
