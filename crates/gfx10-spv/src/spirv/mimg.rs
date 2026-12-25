//! GFX10.3 MIMG instruction classification ([`MimgOp`], [`SampleModifiers`],
//! [`ImageAtomicSpec`]) and [`parse_mimg`].

use super::{
    OP_ATOMIC_AND, OP_ATOMIC_COMPARE_EXCHANGE, OP_ATOMIC_EXCHANGE, OP_ATOMIC_I_ADD,
    OP_ATOMIC_I_SUB, OP_ATOMIC_OR, OP_ATOMIC_S_MAX, OP_ATOMIC_S_MIN, OP_ATOMIC_U_MAX,
    OP_ATOMIC_U_MIN, OP_ATOMIC_XOR,
};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub(super) struct SampleModifiers {
    pub(super) compare: bool,
    pub(super) grad: bool,
    pub(super) bias: bool,
    pub(super) lod: bool,
    pub(super) lod_zero: bool,
    pub(super) clamp: bool,
    pub(super) offset: bool,
}

impl SampleModifiers {
    pub(super) fn is_implicit_lod(self) -> bool {
        !self.lod && !self.lod_zero && !self.grad
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct ImageAtomicSpec {
    pub(super) spirv_op: u32,
    pub(super) compare_exchange: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum MimgOp {
    Load { mip: bool },
    Store { mip: bool },
    GetResinfo,
    GetLod,
    Sample(SampleModifiers),
    Gather4(SampleModifiers),
    Atomic(ImageAtomicSpec),
}

impl MimgOp {
    pub(super) fn uses_sampler(self) -> bool {
        matches!(self, Self::Sample(_) | Self::Gather4(_) | Self::GetLod)
    }

    pub(super) fn allows_cube(self) -> bool {
        matches!(
            self,
            Self::Sample(_) | Self::Gather4(_) | Self::GetLod | Self::GetResinfo
        )
    }
}

/// Table-driven parser for supported GFX10.3 MIMG opcodes.
pub(super) fn parse_mimg(name: &str) -> Option<MimgOp> {
    match name {
        "image_load" => return Some(MimgOp::Load { mip: false }),
        "image_load_mip" => return Some(MimgOp::Load { mip: true }),
        "image_store" => return Some(MimgOp::Store { mip: false }),
        "image_store_mip" => return Some(MimgOp::Store { mip: true }),
        "image_get_resinfo" => return Some(MimgOp::GetResinfo),
        "image_get_lod" => return Some(MimgOp::GetLod),
        "image_atomic_swap" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                spirv_op: OP_ATOMIC_EXCHANGE,
                compare_exchange: false,
            }));
        }
        "image_atomic_cmpswap" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                spirv_op: OP_ATOMIC_COMPARE_EXCHANGE,
                compare_exchange: true,
            }));
        }
        "image_atomic_add" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                spirv_op: OP_ATOMIC_I_ADD,
                compare_exchange: false,
            }));
        }
        "image_atomic_sub" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                spirv_op: OP_ATOMIC_I_SUB,
                compare_exchange: false,
            }));
        }
        "image_atomic_smin" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                spirv_op: OP_ATOMIC_S_MIN,
                compare_exchange: false,
            }));
        }
        "image_atomic_umin" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                spirv_op: OP_ATOMIC_U_MIN,
                compare_exchange: false,
            }));
        }
        "image_atomic_smax" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                spirv_op: OP_ATOMIC_S_MAX,
                compare_exchange: false,
            }));
        }
        "image_atomic_umax" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                spirv_op: OP_ATOMIC_U_MAX,
                compare_exchange: false,
            }));
        }
        "image_atomic_and" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                spirv_op: OP_ATOMIC_AND,
                compare_exchange: false,
            }));
        }
        "image_atomic_or" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                spirv_op: OP_ATOMIC_OR,
                compare_exchange: false,
            }));
        }
        "image_atomic_xor" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                spirv_op: OP_ATOMIC_XOR,
                compare_exchange: false,
            }));
        }
        _ => {}
    }
    let (is_gather, rest) = if let Some(rest) = name.strip_prefix("image_sample") {
        (false, rest)
    } else if let Some(rest) = name.strip_prefix("image_gather4") {
        (true, rest)
    } else {
        return None;
    };
    let mut mods = SampleModifiers::default();
    for token in rest.split('_').filter(|t| !t.is_empty()) {
        match token {
            "c" => mods.compare = true,
            "d" if !is_gather => mods.grad = true,
            "b" => mods.bias = true,
            "l" => mods.lod = true,
            "lz" => mods.lod_zero = true,
            "cl" => mods.clamp = true,
            "o" => mods.offset = true,
            _ => return None,
        }
    }
    Some(if is_gather {
        MimgOp::Gather4(mods)
    } else {
        MimgOp::Sample(mods)
    })
}
