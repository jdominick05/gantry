//! GFX10.3 MIMG instruction classification ([`MimgOp`], [`SampleModifiers`],
//! [`ImageAtomicOp`], [`ImageCasOp`], [`ImageAtomicSpec`]) and [`parse_mimg`].

use super::{
    OP_ATOMIC_AND, OP_ATOMIC_COMPARE_EXCHANGE, OP_ATOMIC_EXCHANGE, OP_ATOMIC_I_ADD,
    OP_ATOMIC_I_SUB, OP_ATOMIC_OR, OP_ATOMIC_S_MAX, OP_ATOMIC_S_MIN, OP_ATOMIC_U_MAX,
    OP_ATOMIC_U_MIN, OP_ATOMIC_XOR,
};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub(super) struct SampleModifiers {
    pub(super) compare: bool,
    pub(super) grad: bool,
    pub(super) g16: bool,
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

    /// Normalize modifiers for deduplicated sample-helper keys: 16-bit
    /// gradients (`_g16`) are unpacked to `f32` before calling the helper, so
    /// `_d` and `_d_g16` (and `_cd` / `_cd_g16`) share the same helper body.
    pub(super) fn helper_key(self) -> Self {
        Self { g16: false, ..self }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum ImageCasOp {
    /// `image_atomic_inc`: `(old >= limit) ? 0 : old + 1` (unsigned).
    Inc,
    /// `image_atomic_dec`: `(old == 0 || old > limit) ? limit : old - 1` (unsigned).
    Dec,
    /// `image_atomic_fcmpswap`: `(old == cmp) ? src : old` (IEEE-754 float equality).
    FCmpSwap,
    /// `image_atomic_fmin`: `(src < old) ? src : old` (IEEE-754 ordered `<`).
    FMin,
    /// `image_atomic_fmax`: `(src > old) ? src : old` (IEEE-754 ordered `>`).
    FMax,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum ImageAtomicOp {
    /// Native SPIR-V `OpAtomic*` instruction (`OP_ATOMIC_*`).
    Direct(u32),
    /// Portable CAS-loop lowering via `OpAtomicLoad` + `OpAtomicCompareExchange`.
    Cas(ImageCasOp),
}

impl ImageAtomicOp {
    pub(super) fn is_float_cas(self) -> bool {
        matches!(
            self,
            Self::Cas(ImageCasOp::FCmpSwap | ImageCasOp::FMin | ImageCasOp::FMax)
        )
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct ImageAtomicSpec {
    pub(super) op: ImageAtomicOp,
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

    pub(super) fn helper_key(self) -> Self {
        match self {
            Self::Sample(mods) => Self::Sample(mods.helper_key()),
            other => other,
        }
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
                op: ImageAtomicOp::Direct(OP_ATOMIC_EXCHANGE),
                compare_exchange: false,
            }));
        }
        "image_atomic_cmpswap" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                op: ImageAtomicOp::Direct(OP_ATOMIC_COMPARE_EXCHANGE),
                compare_exchange: true,
            }));
        }
        "image_atomic_add" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                op: ImageAtomicOp::Direct(OP_ATOMIC_I_ADD),
                compare_exchange: false,
            }));
        }
        "image_atomic_sub" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                op: ImageAtomicOp::Direct(OP_ATOMIC_I_SUB),
                compare_exchange: false,
            }));
        }
        "image_atomic_smin" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                op: ImageAtomicOp::Direct(OP_ATOMIC_S_MIN),
                compare_exchange: false,
            }));
        }
        "image_atomic_umin" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                op: ImageAtomicOp::Direct(OP_ATOMIC_U_MIN),
                compare_exchange: false,
            }));
        }
        "image_atomic_smax" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                op: ImageAtomicOp::Direct(OP_ATOMIC_S_MAX),
                compare_exchange: false,
            }));
        }
        "image_atomic_umax" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                op: ImageAtomicOp::Direct(OP_ATOMIC_U_MAX),
                compare_exchange: false,
            }));
        }
        "image_atomic_and" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                op: ImageAtomicOp::Direct(OP_ATOMIC_AND),
                compare_exchange: false,
            }));
        }
        "image_atomic_or" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                op: ImageAtomicOp::Direct(OP_ATOMIC_OR),
                compare_exchange: false,
            }));
        }
        "image_atomic_xor" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                op: ImageAtomicOp::Direct(OP_ATOMIC_XOR),
                compare_exchange: false,
            }));
        }
        "image_atomic_inc" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                op: ImageAtomicOp::Cas(ImageCasOp::Inc),
                compare_exchange: false,
            }));
        }
        "image_atomic_dec" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                op: ImageAtomicOp::Cas(ImageCasOp::Dec),
                compare_exchange: false,
            }));
        }
        "image_atomic_fcmpswap" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                op: ImageAtomicOp::Cas(ImageCasOp::FCmpSwap),
                compare_exchange: true,
            }));
        }
        "image_atomic_fmin" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                op: ImageAtomicOp::Cas(ImageCasOp::FMin),
                compare_exchange: false,
            }));
        }
        "image_atomic_fmax" => {
            return Some(MimgOp::Atomic(ImageAtomicSpec {
                op: ImageAtomicOp::Cas(ImageCasOp::FMax),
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
            // AMD "RDNA 2" ISA Reference Guide §8.2 / §12.16 (Table 101):
            // `IMAGE_SAMPLE_CD*` ("Sample texture map, with user derivatives
            // (LOD per quad)") carries the same explicit derivative VADDR
            // layout as `IMAGE_SAMPLE_D*` while allowing coarse quad-wide LOD
            // evaluation. Per Vulkan 1.3 Specification §16.8.1 ("Scale Factor
            // Operation") and §16.8.2 ("Level-of-Detail Operation") together
            // with SPIR-V 1.6 §3.42.10 (`OpImageSampleExplicitLod` with `Grad`),
            // lowering `_cd` identically to `_d` computes per-invocation LOD
            // from those explicit derivatives, satisfying the explicit-gradient
            // sampling contract.
            "d" | "cd" if !is_gather => mods.grad = true,
            "g16" if !is_gather && mods.grad => mods.g16 = true,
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
